"""Locked-in trades ("structures") built from contracts, and their cost over time.

A structure is a set of legs (buy YES or NO on one market) whose combined payout is the same
in every outcome. Three shapes are possible between Kalshi thresholds and Polymarket brackets:

    direct      same outcome set on both venues
                  K YES + P NO  -> pays $1        K NO + P YES  -> pays $1
    complement  P is exactly "not K" (e.g. P "2.9% or less" vs K "more than 2.9%")
                  K YES + P YES -> pays $1        K NO + P NO   -> pays $1
    ladder      P is one bracket [a, b] and Kalshi lists "more than a-1" (U) and "more than b" (V)
                  P NO + U YES + V NO   -> pays $2
                  P YES + U NO + V YES  -> pays $1

Every structure's payout is verified by enumerating outcomes (`payout_profile`).
Edge per structure = payout - sum of leg ask prices - fees.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import product

import numpy as np
import pandas as pd

from .config import BACKTEST, FEES, BacktestConfig, FeeConfig
from .contracts import INF, Contract


@dataclass(frozen=True)
class Leg:
    venue: str
    market_id: str
    side: str                    # "yes" or "no"
    lo: float = -INF             # outcome set of the market (ticks), for payout checks
    hi: float = INF

    def pays(self, x: float) -> bool:
        inside = self.lo <= x <= self.hi
        return inside if self.side == "yes" else not inside


@dataclass(frozen=True)
class Structure:
    sid: str
    kind: str
    family: str
    legs: tuple[Leg, ...]
    payout: float
    notes: tuple[str, ...] = field(default=())


def payout_profile(legs: tuple[Leg, ...], lo: float, hi: float) -> set[float]:
    grid = range(int(lo) - 3, int(hi) + 4)
    return {sum(leg.pays(x) for leg in legs) for x in grid}


def _leg(c: Contract, side: str) -> Leg:
    return Leg(c.venue, c.market_id, side, c.lo, c.hi)


def _fam(c: Contract) -> str:
    f = c.family
    return f"{f.indicator}:{f.region}:{f.period}"


def _label(c: Contract) -> str:
    if c.lo == c.hi:
        return f"={c.lo:g}"
    if c.hi == INF:
        return f">={c.lo:g}"
    if c.lo == -INF:
        return f"<={c.hi:g}"
    return f"[{c.lo:g},{c.hi:g}]"


def build_structures(contracts: list[Contract]) -> list[Structure]:
    by_fam: dict = {}
    for c in contracts:
        by_fam.setdefault(c.family, {"kalshi": [], "polymarket": []})[c.venue].append(c)
    out: list[Structure] = []
    for fam, v in by_fam.items():
        ks = {(c.lo, c.hi): c for c in v["kalshi"]}
        for p in v["polymarket"]:
            notes = tuple(p.notes)
            fname = _fam(p)
            if (k := ks.get((p.lo, p.hi))) is not None:
                n = notes + tuple(k.notes)
                out += [
                    Structure(f"{fname} direct {_label(p)} A", "direct", fname,
                              (_leg(k, "yes"), _leg(p, "no")), 1.0, n),
                    Structure(f"{fname} direct {_label(p)} B", "direct", fname,
                              (_leg(k, "no"), _leg(p, "yes")), 1.0, n)]
                continue
            comp = next((k for k in v["kalshi"] if k.complement_of(p)), None)
            if comp is not None:
                n = notes + tuple(comp.notes)
                out += [
                    Structure(f"{fname} complement {_label(p)} A", "complement", fname,
                              (_leg(comp, "yes"), _leg(p, "yes")), 1.0, n),
                    Structure(f"{fname} complement {_label(p)} B", "complement", fname,
                              (_leg(comp, "no"), _leg(p, "no")), 1.0, n)]
                continue
            if p.lo > -INF and p.hi < INF:
                u, w = ks.get((p.lo, INF)), ks.get((p.hi + 1, INF))
                if u is not None and w is not None:
                    n = notes + tuple(u.notes) + tuple(w.notes)
                    out += [
                        Structure(f"{fname} ladder {_label(p)} A", "ladder", fname,
                                  (_leg(p, "no"), _leg(u, "yes"), _leg(w, "no")), 2.0, n),
                        Structure(f"{fname} ladder {_label(p)} B", "ladder", fname,
                                  (_leg(p, "yes"), _leg(u, "no"), _leg(w, "yes")), 1.0, n)]
    for s in out:  # every structure must pay the same in every outcome
        finite = [b for leg in s.legs for b in (leg.lo, leg.hi) if not math.isinf(b)]
        prof = payout_profile(s.legs, min(finite), max(finite))
        assert prof == {s.payout}, (s.sid, prof)
    return out


def pairs_from_matches(matches: pd.DataFrame) -> list[Structure]:
    """Text-matched pairs taken at face value as equivalent (the naive baseline)."""
    out = []
    for m in matches.itertuples():
        fam = f"text:{m.kalshi_id}"
        notes = tuple(str(m.flags).split(";")) if isinstance(m.flags, str) and m.flags else ()
        k, p = m.kalshi_id, m.poly_id
        out += [Structure(f"{k} ~ {p[:10]} A", "text", fam,
                          (Leg("kalshi", k, "yes"), Leg("polymarket", p, "no")), 1.0, notes),
                Structure(f"{k} ~ {p[:10]} B", "text", fam,
                          (Leg("kalshi", k, "no"), Leg("polymarket", p, "yes")), 1.0, notes)]
    return out


# ---------------------------------------------------------------------- costs over time

def _bars(freq: str, span: str) -> int:
    return max(1, int(pd.Timedelta(span) / pd.Timedelta(freq)))


def resample(q: pd.DataFrame, cfg: BacktestConfig) -> pd.DataFrame:
    """Last quote in each bar, labelled by the bar's end.

    Kalshi candles are stamped exactly at the period end; Polymarket samples arrive a few
    seconds after the hour (e.g. 13:00:19). Rounding to the minute first keeps a 13:00:19
    sample in the 13:00 bar instead of pushing it an hour later.
    """
    q = q.assign(ts=q.ts.dt.round("1min"))
    q = q.set_index("ts")[["yes_bid", "yes_ask", "price"]].sort_index()
    r = q.resample(cfg.bar, label="right", closed="right").last()
    return r.ffill(limit=_bars(cfg.bar, cfg.max_staleness))


def kalshi_fee_vec(price, contracts: int, fees: FeeConfig):
    raw = fees.kalshi_taker_rate * contracts * price * (1 - price)
    return np.ceil(np.round(raw * 100, 6)) / 100 / contracts


def poly_fee_vec(price, fees: FeeConfig):
    return fees.poly_taker_rate * price * (1 - price)


def leg_ask(leg: Leg, r: pd.DataFrame, cfg: BacktestConfig) -> pd.Series:
    """Price to BUY this leg now, in dollars; NaN where it isn't tradable."""
    if leg.venue == "kalshi":
        bid = r.yes_bid.fillna(r.price - cfg.kalshi_half_spread_fallback)
        ask = r.yes_ask.fillna(r.price + cfg.kalshi_half_spread_fallback)
        # Kalshi reports 0 for an empty side of the book.
        px = ask.where(ask > 0) if leg.side == "yes" else (1 - bid).where(bid > 0)
    else:
        h = cfg.poly_half_spread
        price = r.price
        if cfg.poly_smoothing_bars > 1:
            # Thin Polymarket markets print one-hour spikes (0.03 -> 0.31 -> 0.03) that no one
            # could trade against. A trailing median ignores a single-bar spike and uses only
            # past data, so it adds no look-ahead.
            k = cfg.poly_smoothing_bars
            price = price.rolling(k, min_periods=k).median()
        px = price + h if leg.side == "yes" else 1 - price + h
    return px.where((px > 0) & (px < 1))


def structure_spreads(s: Structure, quotes: dict, close_time=None,
                      cfg: BacktestConfig = BACKTEST, fees: FeeConfig = FEES) -> pd.DataFrame:
    """Per-bar cost and net edge of buying every leg of `s`."""
    cols = []
    for i, leg in enumerate(s.legs):
        q = quotes.get((leg.venue, leg.market_id))
        if q is None or q.empty:
            return pd.DataFrame()
        cols.append(leg_ask(leg, resample(q, cfg), cfg).rename(f"leg{i}"))
    df = pd.concat(cols, axis=1, join="inner").dropna()
    if close_time is not None and pd.notna(close_time):
        df = df[df.index < close_time]
    if df.empty:
        return df
    n = cfg.contracts
    fee = sum((kalshi_fee_vec(df[f"leg{i}"].values, n, fees) if leg.venue == "kalshi"
               else poly_fee_vec(df[f"leg{i}"].values, fees)) for i, leg in enumerate(s.legs))
    df["cost_ex_fees"] = df[[f"leg{i}" for i in range(len(s.legs))]].sum(axis=1)
    df["fees"] = fee + fees.fixed_cost_usd / n
    df["gross_edge"] = s.payout - df.cost_ex_fees
    df["net_edge"] = df.gross_edge - df.fees
    df["sid"] = s.sid
    return df
