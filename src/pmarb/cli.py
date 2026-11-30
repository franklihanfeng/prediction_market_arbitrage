"""Command line entry point.

    python -m pmarb.cli demo                       # offline, SYNTHETIC sample
    python -m pmarb.cli fetch --start 2025-01-01   # live public APIs, no keys
    python -m pmarb.cli match | backtest | report  # rerun stages from cached data
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from . import backtest, kalshi, matching, plots, polymarket, synthetic
from .config import BACKTEST, DATA_DIR, FEES, MATCH, PROCESSED_DIR, RAW_DIR, REPORTS_DIR
from .http import CachedClient
from .schema import finalize_markets, finalize_quotes

MANUAL = DATA_DIR / "matches_manual.csv"


def _save(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _load_markets(d: Path) -> pd.DataFrame:
    return finalize_markets(pd.read_csv(d / "markets.csv").to_dict("records"))


def _load_quotes(d: Path) -> pd.DataFrame:
    return finalize_quotes(pd.read_csv(d / "quotes.csv.gz").to_dict("records"))


def apply_manual(matches: pd.DataFrame, markets: pd.DataFrame) -> pd.DataFrame:
    """data/matches_manual.csv: kalshi_id,poly_id,action  (action = add | drop)."""
    if not MANUAL.exists():
        return matches
    man = pd.read_csv(MANUAL)
    drop = man[man.action == "drop"]
    keep = ~matches.set_index(["kalshi_id", "poly_id"]).index.isin(
        list(zip(drop.kalshi_id, drop.poly_id)))
    matches = matches[keep]
    q = markets.set_index(["venue", "market_id"]).question
    adds = [{"kalshi_id": r.kalshi_id, "poly_id": r.poly_id,
             "kalshi_question": q.get(("kalshi", r.kalshi_id), ""),
             "poly_question": q.get(("polymarket", r.poly_id), ""),
             "text_score": None, "close_gap_days": None, "flags": "manual"}
            for r in man[man.action == "add"].itertuples()]
    return pd.concat([matches, pd.DataFrame(adds)], ignore_index=True) if adds else matches


def do_match(markets: pd.DataFrame) -> pd.DataFrame:
    k = markets[markets.venue == "kalshi"]
    p = markets[markets.venue == "polymarket"]
    return apply_manual(matching.match_markets(k, p, MATCH), markets)


def cmd_fetch(args):
    client = CachedClient(RAW_DIR)
    end = args.end or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    print(f"Kalshi: series {MATCH.kalshi_series}")
    km = kalshi.fetch_markets(client, MATCH.kalshi_series, status=args.kalshi_status)
    km = km[(km.close_time >= args.start) & (km.close_time <= end)]
    print(f"  {len(km)} markets")
    print(f"Polymarket: keyword filter {MATCH.poly_keywords}")
    pm = polymarket.fetch_markets(client, MATCH.poly_keywords, args.start, end)
    print(f"  {len(pm)} binary markets")
    markets = pd.concat([km, pm], ignore_index=True)
    matches = do_match(markets)
    print(f"Matched {len(matches)} pairs; fetching price history for them")
    meta = markets.set_index(["venue", "market_id"])
    frames = []
    for i, m in enumerate(matches.itertuples(), 1):
        k = meta.loc[("kalshi", m.kalshi_id)]
        p = meta.loc[("polymarket", m.poly_id)]
        close = min(k.close_time, p.close_time)
        t1 = int(close.timestamp())
        t0 = int((close - timedelta(days=args.lookback_days)).timestamp())
        frames.append(kalshi.fetch_candles(client, k.series, m.kalshi_id, t0, t1, "1h"))
        frames.append(polymarket.fetch_history(client, m.poly_id, p.yes_token, t0, t1, 60))
        print(f"  [{i}/{len(matches)}] {m.kalshi_id}")
    quotes = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    _save(markets, PROCESSED_DIR / "markets.csv")
    _save(matches, PROCESSED_DIR / "matches.csv")
    _save(quotes, PROCESSED_DIR / "quotes.csv.gz")
    print(f"Saved to {PROCESSED_DIR}")


def cmd_match(args):
    markets = _load_markets(args.data)
    matches = do_match(markets)
    _save(matches, args.data / "matches.csv")
    print(matches[["kalshi_id", "poly_id", "text_score", "flags"]].to_string(index=False))


def run_backtest(data: Path, out: Path):
    markets, quotes = _load_markets(data), _load_quotes(data)
    matches = pd.read_csv(data / "matches.csv", keep_default_na=False)
    spreads, episodes = backtest.run(matches, markets, quotes, BACKTEST, FEES)
    summary = backtest.summarize(spreads, episodes, BACKTEST)
    out.mkdir(parents=True, exist_ok=True)
    _save(spreads, out / "spreads.csv.gz")
    _save(episodes, out / "episodes.csv")
    _save(matches, out / "matches.csv")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return matches, spreads, episodes, summary


def write_report(out: Path, matches, spreads, episodes, summary, banner: str | None):
    fig = out / "figures"
    fig.mkdir(parents=True, exist_ok=True)
    lines = [f"# Results{' (' + banner + ')' if banner else ''}", ""]
    if banner:
        lines += [f"> **{banner}.** These numbers come from generated data and only show "
                  "that the pipeline runs end to end. They are not findings about real markets.",
                  ""]
    lines += ["Assumptions: Kalshi taker fee "
              f"{FEES.kalshi_taker_rate:.3f}·C·P·(1−P) rounded up to the cent, Polymarket fee rate "
              f"{FEES.poly_taker_rate}, Polymarket half-spread {BACKTEST.poly_half_spread:.2f}, "
              f"{BACKTEST.contracts} contracts per trade, execution {BACKTEST.execution_lag_bars} "
              f"bar ({BACKTEST.bar}) after the signal.", "", "## Summary", "",
              "| Metric | Value |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in summary.items()]
    lines += ["", "## Matched pairs", "",
              "| Kalshi | Polymarket | Text score | Flags |", "|---|---|---|---|"]
    for m in matches.itertuples():
        lines.append(f"| {m.kalshi_question} | {m.poly_question} | {m.text_score} | "
                     f"{m.flags or '—'} |")
    if not spreads.empty:
        plots.edge_histogram(spreads, fig / "edge_histogram.png", banner)
        plots.episode_durations(episodes, fig / "episode_durations.png", banner)
        best = spreads.groupby(["kalshi_id", "poly_id"]).net_edge.max().idxmax()
        sp = spreads[(spreads.kalshi_id == best[0]) & (spreads.poly_id == best[1])]
        q = matches.set_index(["kalshi_id", "poly_id"]).loc[best]
        title = str(q.kalshi_question if isinstance(q, pd.Series) else q.iloc[0].kalshi_question)
        plots.pair_chart(sp, title[:80], fig / "example_pair.png", banner)
        lines += ["", "## Charts", "", "![Edge histogram](figures/edge_histogram.png)", "",
                  "![Example pair](figures/example_pair.png)", "",
                  "![Episode durations](figures/episode_durations.png)"]
        if len(episodes):
            per = (episodes.groupby(["kalshi_id", "poly_id"])
                   .agg(episodes=("bars", "size"), hours=("hours", "sum"),
                        median_entry_edge=("entry_edge", "median"),
                        realized_pnl=("realized_pnl", "sum"),
                        resolved_same=("resolved_same", "min")).reset_index())
            lines += ["", "## Per pair", "", per.to_markdown(index=False, floatfmt=".4f")
                      if _has_tabulate() else per.to_string(index=False)]
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote {out / 'RESULTS.md'}")


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


def cmd_backtest(args):
    _, _, _, summary = run_backtest(args.data, args.out)
    print(json.dumps(summary, indent=2, default=str))


def cmd_report(args):
    matches, spreads, episodes, summary = run_backtest(args.data, args.out)
    write_report(args.out, matches, spreads, episodes, summary, None)


def cmd_demo(args):
    d = DATA_DIR / "sample" / "synthetic"
    if args.regenerate or not (d / "quotes.csv.gz").exists():
        markets, quotes = synthetic.generate()
        _save(markets, d / "markets.csv")
        _save(quotes, d / "quotes.csv.gz")
    markets = _load_markets(d)
    _save(do_match(markets), d / "matches.csv")
    out = REPORTS_DIR / "demo"
    matches, spreads, episodes, summary = run_backtest(d, out)
    write_report(out, matches, spreads, episodes, summary, "SYNTHETIC DEMO DATA")
    print(json.dumps(summary, indent=2, default=str))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pmarb")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="pull markets + price history from the public APIs")
    f.add_argument("--start", default="2025-01-01")
    f.add_argument("--end", default=None)
    f.add_argument("--lookback-days", type=int, default=60)
    f.add_argument("--kalshi-status", default="settled")
    f.set_defaults(fn=cmd_fetch)
    for name, fn in (("match", cmd_match), ("backtest", cmd_backtest), ("report", cmd_report)):
        s = sub.add_parser(name)
        s.add_argument("--data", type=Path, default=PROCESSED_DIR)
        s.add_argument("--out", type=Path, default=REPORTS_DIR / "live")
        s.set_defaults(fn=fn)
    d = sub.add_parser("demo", help="run everything offline on the synthetic sample")
    d.add_argument("--regenerate", action="store_true")
    d.set_defaults(fn=cmd_demo)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
