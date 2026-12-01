"""Two venues' prices for the SAME event, side by side.

A locked-in structure (see structures.py) is built from contracts whose outcome sets line up
exactly. That also means each venue quotes an implied probability for one common event E:

    direct      E = the shared outcome set     p_K = mid(K)          p_P = price(P)
    complement  E = P's outcome set            p_K = 1 - mid(K)      p_P = price(P)
    ladder      E = P's bracket [a, b]         p_K = mid(U) - mid(V) p_P = price(P)
                (U = Kalshi "above a-1", V = Kalshi "above b")

These paired series are the input to the price-discovery, limits-to-arbitrage and
head-to-head accuracy studies. Polymarket prices are used RAW here (no smoothing): a
trailing median would delay Polymarket by construction and bias any lead-lag measure.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .contracts import Contract
from .structures import Structure

KALSHI_FEE_RATE = 0.07


@dataclass(frozen=True)
class EventPair:
    pid: str                    # e.g. "cpi_yoy:us:2026-09 ladder =33"
    family: str
    kind: str                   # direct | complement | ladder
    poly_id: str
    kalshi_legs: tuple          # ((market_id, sign), ...): p_K = sum(sign * mid) + const
    const: float                # 1.0 for complement (1 - mid), else 0.0


def event_pairs(structs: list[Structure]) -> list[EventPair]:
    """One EventPair per Polymarket market that is part of an exact structure."""
    out, seen = [], set()
    for s in structs:
        if not s.sid.endswith(" A"):
            continue
        poly = next(leg for leg in s.legs if leg.venue == "polymarket")
        ks = [leg for leg in s.legs if leg.venue == "kalshi"]
        pid = s.sid[:-2]
        if pid in seen:
            continue
        seen.add(pid)
        if s.kind == "direct":
            legs, const = ((ks[0].market_id, 1.0),), 0.0
        elif s.kind == "complement":
            legs, const = ((ks[0].market_id, -1.0),), 1.0
        elif s.kind == "ladder":
            # A-structure legs: P NO, U YES, V NO (see structures.build_structures)
            u, v = ks[0], ks[1]
            legs, const = ((u.market_id, 1.0), (v.market_id, -1.0)), 0.0
        else:
            continue
        out.append(EventPair(pid, s.family, s.kind, poly.market_id, legs, const))
    return out


def _bars(q: pd.DataFrame, bar: str, max_staleness: str) -> pd.DataFrame:
    q = q.assign(ts=q.ts.dt.round("1min")).set_index("ts")[["yes_bid", "yes_ask", "price"]]
    r = q.sort_index().resample(bar, label="right", closed="right").last()
    limit = max(1, int(pd.Timedelta(max_staleness) / pd.Timedelta(bar)))
    return r.ffill(limit=limit)


def kalshi_mid(r: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Mid and half-spread from Kalshi bid/ask; NaN where either side of the book is empty."""
    bid, ask = r.yes_bid, r.yes_ask
    ok = (bid > 0) & (ask > 0) & (ask >= bid) & (ask < 1)
    return ((bid + ask) / 2).where(ok), ((ask - bid) / 2).where(ok)


def pair_frame(p: EventPair, quotes: dict, close_time=None, bar: str = "1h",
               max_staleness: str = "6h") -> pd.DataFrame:
    """Per-bar implied probability of the event on each venue, plus liquidity measures.

    Columns: p_k, p_p, gap (= p_k - p_p), k_half_spread (sum over Kalshi legs),
    k_fee (Kalshi taker fee per contract at the mid, summed over legs).
    """
    pq = quotes.get(("polymarket", p.poly_id))
    if pq is None or pq.empty:
        return pd.DataFrame()
    cols = {"p_p": _bars(pq, bar, max_staleness).price}
    pk = p.const
    hs = 0.0
    fee = 0.0
    for mid_id, sign in p.kalshi_legs:
        kq = quotes.get(("kalshi", mid_id))
        if kq is None or kq.empty:
            return pd.DataFrame()
        mid, half = kalshi_mid(_bars(kq, bar, max_staleness))
        pk = pk + sign * mid
        hs = hs + half
        fee = fee + KALSHI_FEE_RATE * mid * (1 - mid)
    cols.update(p_k=pk, k_half_spread=hs, k_fee=fee)
    df = pd.concat(cols, axis=1, sort=True).dropna()
    if close_time is not None and pd.notna(close_time):
        df = df[df.index < close_time]
    df = df[(df.p_k > -0.05) & (df.p_k < 1.05)]
    df["gap"] = df.p_k - df.p_p
    return df


def realized_event(p: EventPair, results: dict) -> float | None:
    """1.0 if the event happened, from Polymarket's settlement (Kalshi's as a fallback)."""
    r = results.get(("polymarket", p.poly_id))
    if r in ("yes", "no"):
        return 1.0 if r == "yes" else 0.0
    vals = []
    for mid_id, sign in p.kalshi_legs:
        rk = results.get(("kalshi", mid_id))
        if rk not in ("yes", "no"):
            return None
        vals.append(sign * (1.0 if rk == "yes" else 0.0))
    return float(p.const + sum(vals))


def build_pair_frames(pairs: list[EventPair], markets: pd.DataFrame, quotes_by_key: dict,
                      bar: str = "1h", max_staleness: str = "6h") -> dict[str, pd.DataFrame]:
    close = markets.set_index(["venue", "market_id"]).close_time.to_dict()
    out = {}
    for p in pairs:
        cts = [close.get(("polymarket", p.poly_id))] + [close.get(("kalshi", k))
                                                        for k, _ in p.kalshi_legs]
        cts = [t for t in cts if t is not None and pd.notna(t)]
        ct = min(cts) if cts else None
        df = pair_frame(p, quotes_by_key, ct, bar, max_staleness)
        if len(df):
            out[p.pid] = df
    return out


def quotes_by_key(quotes: pd.DataFrame) -> dict:
    return {k: g for k, g in quotes.groupby(["venue", "market_id"])}


def pair_meta(pairs: list[EventPair], markets: pd.DataFrame) -> pd.DataFrame:
    mk = markets.set_index(["venue", "market_id"])
    rows = []
    for p in pairs:
        pv = mk.loc[("polymarket", p.poly_id)] if ("polymarket", p.poly_id) in mk.index else None
        rows.append({"pid": p.pid, "family": p.family, "kind": p.kind,
                     "indicator": p.family.split(":")[0],
                     "poly_volume": float(pv.volume) if pv is not None and pd.notna(pv.volume)
                     else np.nan,
                     "close_time": pv.close_time if pv is not None else pd.NaT})
    return pd.DataFrame(rows)


def contracts_by_key(cs: list[Contract]) -> dict:
    return {(c.venue, c.market_id): c for c in cs}
