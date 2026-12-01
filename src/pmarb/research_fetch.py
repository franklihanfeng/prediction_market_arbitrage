"""Wider data pull for the four research studies (needs internet; no API keys).

    python -m pmarb.cli fetch-research --start 2025-01-01

Writes data/research/:
    markets.csv          Kalshi macro series (live AND historical endpoints) + Polymarket
                         macro markets, closing between --start and --end
    quotes.csv.gz        hourly prices for every settled macro market (calibration) and
                         every leg of an exact cross-venue pair (lead-lag, limits)
    quotes_1m.csv.gz     one-minute prices for pair legs from 3h before to 24h after each
                         CPI release and FOMC decision the pair was trading across
    fed_futures.csv      daily settles of 30-day fed funds futures (Yahoo Finance chart API)
    effr.csv             daily effective fed funds rate (FRED series DFF)
    wide/markets.csv     (with --wide) every settled market on both venues in a window,
                         any topic, for the LLM matching study

Every request is cached under data/raw, so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import io
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from . import contracts, events, kalshi, polymarket
from .config import DATA_DIR, MATCH, RAW_DIR
from .fedwatch import contract_code
from .http import CachedClient
from .pairs import event_pairs
from .schema import finalize_markets, finalize_quotes
from .structures import build_structures

OUT = DATA_DIR / "research"
YAHOO_CHART = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv"


def _save(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"  wrote {path} ({len(df):,} rows)")


def _ts(t: pd.Timestamp) -> int:
    return int(t.timestamp())


# ------------------------------------------------------------------------------ markets


def macro_universe(client: CachedClient, start: str, end: str) -> pd.DataFrame:
    print(f"Kalshi series {MATCH.kalshi_series} (live and historical)")
    km = kalshi.fetch_markets(client, MATCH.kalshi_series, "settled", include_historical=True)
    km = km[(km.close_time >= start) & (km.close_time <= end)]
    print(f"  {len(km)} settled Kalshi markets")
    print("Polymarket macro markets")
    pm = polymarket.fetch_markets(client, MATCH.poly_keywords, start, end)
    return pd.concat([km, pm], ignore_index=True)


def wide_universe(client: CachedClient, start: str, end: str, max_per_venue: int = 20000
                  ) -> pd.DataFrame:
    """Settled markets on any topic. Kalshi multivariate combos (KXMVE...) are skipped."""
    t0, t1 = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    rows = []
    extra = {"min_close_ts": _ts(t0), "max_close_ts": _ts(t1)}
    for m in kalshi.iter_markets(client, None, "settled", extra=extra):
        if str(m.get("ticker", "")).startswith("KXMVE"):
            continue
        rows.append(kalshi.parse_market(m))
        if len(rows) >= max_per_venue:
            print(f"  Kalshi: stopped at {max_per_venue} markets (raise --wide-max)")
            break
    print(f"  Kalshi: {len(rows)} markets")
    prow = []
    for m in polymarket.iter_markets(client, start, end, closed=True):
        r = polymarket.parse_market(m)
        if r:
            prow.append(r)
        if len(prow) >= max_per_venue:
            print(f"  Polymarket: stopped at {max_per_venue} markets (raise --wide-max)")
            break
    print(f"  Polymarket: {len(prow)} binary markets")
    return finalize_markets(rows + prow)


# ------------------------------------------------------------------------------- prices


def history(client: CachedClient, markets: pd.DataFrame, keys: set, lookback_days: int
            ) -> pd.DataFrame:
    meta = markets.set_index(["venue", "market_id"])
    frames = []
    for i, key in enumerate(sorted(keys), 1):
        if key not in meta.index:
            continue
        m = meta.loc[key]
        if pd.isna(m.close_time):
            continue
        t1 = _ts(m.close_time)
        t0 = _ts(m.close_time - timedelta(days=lookback_days))
        try:
            if key[0] == "kalshi":
                series = m.series or str(key[1]).split("-")[0]
                frames.append(kalshi.fetch_candles(client, series, key[1], t0, t1, "1h"))
            else:
                frames.append(polymarket.fetch_history(client, key[1], m.yes_token, t0, t1, 60))
        except Exception as e:  # one bad market should not stop a long run
            print(f"    skipped {key}: {type(e).__name__}: {str(e)[:100]}")
        if i % 50 == 0 or i == len(keys):
            print(f"  {i}/{len(keys)}")
    return pd.concat(frames, ignore_index=True) if frames else finalize_quotes([])


def event_minutes(client: CachedClient, markets: pd.DataFrame, quotes: pd.DataFrame,
                  cal: pd.DataFrame, pre_h: int = 3, post_h: int = 24) -> pd.DataFrame:
    """One-minute prices for pair legs around every event they were trading across."""
    structs = build_structures(contracts.parse_markets(markets))
    pairs = event_pairs(structs)
    meta = markets.set_index(["venue", "market_id"])
    span = quotes.groupby(["venue", "market_id"]).ts.agg(["min", "max"])
    jobs = set()
    for p in pairs:
        legs = [("polymarket", p.poly_id)] + [("kalshi", k) for k, _ in p.kalshi_legs]
        if not all(k in span.index for k in legs):
            continue
        lo = max(span.loc[k, "min"] for k in legs)
        hi = min(span.loc[k, "max"] for k in legs)
        for e in cal.itertuples():
            if lo <= e.ts - pd.Timedelta(hours=pre_h) and e.ts + pd.Timedelta(hours=1) <= hi:
                for k in legs:
                    jobs.add((k, e.ts))
    print(f"  {len(jobs)} (market, event) windows")
    frames = []
    for i, (key, ts) in enumerate(sorted(jobs), 1):
        m = meta.loc[key]
        t0 = _ts(ts - pd.Timedelta(hours=pre_h))
        t1 = _ts(min(ts + pd.Timedelta(hours=post_h), m.close_time))
        try:
            if key[0] == "kalshi":
                series = m.series or str(key[1]).split("-")[0]
                frames.append(kalshi.fetch_candles(client, series, key[1], t0, t1, "1m"))
            else:
                frames.append(polymarket.fetch_history(client, key[1], m.yes_token, t0, t1, 1))
        except Exception as e:
            print(f"    skipped {key} at {ts}: {type(e).__name__}: {str(e)[:100]}")
        if i % 50 == 0 or i == len(jobs):
            print(f"  {i}/{len(jobs)}")
    q = pd.concat(frames, ignore_index=True) if frames else finalize_quotes([])
    return q.drop_duplicates(["venue", "market_id", "ts"])


# ------------------------------------------------------------------- fed funds futures


def parse_yahoo_chart(payload: dict, year: int, month: int) -> pd.DataFrame:
    res = ((payload or {}).get("chart") or {}).get("result") or []
    if not res:
        return pd.DataFrame(columns=["date", "year", "month", "settle"])
    r = res[0]
    ts = r.get("timestamp") or []
    close = (((r.get("indicators") or {}).get("quote") or [{}])[0]).get("close") or []
    df = pd.DataFrame({"date": pd.to_datetime(ts, unit="s", utc=True).tz_convert(events.ET)
                       .tz_localize(None).normalize(), "settle": close})
    df = df.dropna()
    df["year"], df["month"] = year, month
    return df[["date", "year", "month", "settle"]]


def fed_futures(client: CachedClient, start: str, end: str) -> pd.DataFrame:
    t0 = pd.Timestamp(start) - pd.DateOffset(months=2)
    t1 = pd.Timestamp(end) + pd.DateOffset(months=3)
    frames = []
    for mth in pd.period_range(t0, t1, freq="M"):
        sym = contract_code(mth.year, mth.month)
        params = {"period1": _ts(pd.Timestamp(t0, tz="UTC")),
                  "period2": _ts(pd.Timestamp(min(t1, pd.Timestamp(mth.end_time)), tz="UTC")
                                 + pd.Timedelta(days=1)),
                  "interval": "1d"}
        try:
            frames.append(parse_yahoo_chart(client.get(YAHOO_CHART.format(symbol=sym), params),
                                            mth.year, mth.month))
        except Exception as e:
            print(f"    {sym}: {type(e).__name__}: {str(e)[:100]}")
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    print(f"  {out.groupby(['year', 'month']).ngroups if len(out) else 0} contracts")
    return out


def effr(client: CachedClient, start: str) -> pd.DataFrame:
    txt = client.get_text(FRED_CSV, {"id": "DFF", "cosd": start})
    df = pd.read_csv(io.StringIO(txt or ""))
    df.columns = ["date", "effr"]
    df["effr"] = pd.to_numeric(df.effr, errors="coerce")
    return df.dropna()


# --------------------------------------------------------------------------------- run


def run(start: str, end: str | None, lookback_days: int = 30, minutes: bool = True,
        wide: bool = False, wide_start: str | None = None, wide_max: int = 20000,
        out: Path = OUT):
    client = CachedClient(RAW_DIR)
    end = end or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    markets = macro_universe(client, start, end)
    _save(markets, out / "markets.csv")

    parsed = contracts.parse_markets(markets)
    structs = build_structures(parsed)
    pairs = event_pairs(structs)
    keys = {(c.venue, c.market_id) for c in parsed}                  # calibration
    keys |= {(leg.venue, leg.market_id) for s in structs for leg in s.legs}
    keys |= set(zip(markets[markets.venue == "kalshi"].venue,
                    markets[markets.venue == "kalshi"].market_id))
    print(f"{len(structs)} exact structures, {len(pairs)} same-event pairs. "
          f"Hourly history for {len(keys)} markets ({lookback_days} days before close)")
    quotes = history(client, markets, keys, lookback_days)
    _save(quotes, out / "quotes.csv.gz")

    cal = events.calendar(markets)
    if minutes:
        print("One-minute prices around CPI releases and FOMC decisions")
        _save(event_minutes(client, markets, quotes, cal), out / "quotes_1m.csv.gz")

    print("Fed funds futures (Yahoo Finance) and EFFR (FRED)")
    try:
        _save(fed_futures(client, start, end), out / "fed_futures.csv")
    except Exception as e:
        print(f"  futures failed: {e}. Study 3 runs without the FedWatch benchmark, or put "
              "CME FedWatch history in data/research/fedwatch_manual.csv (see README).")
    try:
        _save(effr(client, start), out / "effr.csv")
    except Exception as e:
        print(f"  EFFR failed: {e}")

    if wide:
        ws = wide_start or (pd.Timestamp(end) - pd.Timedelta(days=90)).strftime("%Y-%m-%d")
        print(f"Wide universe (any topic), closing {ws} to {end}")
        _save(wide_universe(client, ws, end, wide_max), out / "wide" / "markets.csv")
    print(f"Done. Now run: python -m pmarb.cli research --data {out}")

