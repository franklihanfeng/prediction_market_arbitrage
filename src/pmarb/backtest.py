"""Turn per-bar structure costs into trade episodes and summary statistics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import BACKTEST, FEES, BacktestConfig, FeeConfig
from .structures import Structure, structure_spreads

EPISODE_COLS = ["sid", "kind", "family", "start", "end", "bars", "hours", "max_edge",
                "entry_ts", "entry_edge", "entry_cost", "contracts", "expected_pnl",
                "realized_pnl", "hold_days", "annualized_return", "resolved_as_planned"]


def find_episodes(sp: pd.DataFrame, cfg: BacktestConfig = BACKTEST) -> list[tuple[int, int]]:
    """Index ranges [i, j] of consecutive bars with net_edge > min_net_edge."""
    if sp.empty:
        return []
    on = (sp.net_edge > cfg.min_net_edge).to_numpy()
    step = pd.Timedelta(cfg.bar)
    contiguous = np.r_[False, (sp.index[1:] - sp.index[:-1]) <= step]
    eps, start = [], None
    for i, flag in enumerate(on):
        if flag and (start is None or not contiguous[i]):
            if start is not None:
                eps.append((start, i - 1))
            start = i
        elif not flag and start is not None:
            eps.append((start, i - 1))
            start = None
    if start is not None:
        eps.append((start, len(on) - 1))
    return [(a, b) for a, b in eps if b - a + 1 >= cfg.min_episode_bars]


def realized_payout(s: Structure, results: dict) -> float | None:
    """What the legs actually paid, from each venue's own settlement."""
    total = 0.0
    for leg in s.legs:
        r = results.get((leg.venue, leg.market_id))
        if r not in ("yes", "no"):
            return None
        total += float(r == leg.side)
    return total


def backtest_structure(s: Structure, quotes: dict, results: dict, close_time,
                       cfg: BacktestConfig = BACKTEST, fees: FeeConfig = FEES):
    sp = structure_spreads(s, quotes, close_time, cfg, fees)
    rows = []
    paid = realized_payout(s, results)
    for a, b in find_episodes(sp, cfg):
        seg = sp.iloc[a:b + 1]
        e = min(a + cfg.execution_lag_bars, len(sp) - 1)
        edge = float(sp.net_edge.iloc[e])
        cost = s.payout - edge
        hold = (close_time - sp.index[e]).total_seconds() / 86400 if pd.notna(close_time) else np.nan
        rows.append({
            "sid": s.sid, "kind": s.kind, "family": s.family,
            "start": seg.index[0], "end": seg.index[-1], "bars": len(seg),
            "hours": len(seg) * pd.Timedelta(cfg.bar).total_seconds() / 3600,
            "max_edge": float(seg.net_edge.max()), "entry_ts": sp.index[e],
            "entry_edge": edge, "entry_cost": cost, "contracts": cfg.contracts,
            "expected_pnl": edge * cfg.contracts,
            "realized_pnl": None if paid is None else (paid - cost) * cfg.contracts,
            "hold_days": hold,
            "annualized_return": (edge / cost) * 365 / hold if hold and hold > 0 else np.nan,
            "resolved_as_planned": None if paid is None else paid == s.payout,
        })
    return sp, pd.DataFrame(rows, columns=EPISODE_COLS)


def run(structures: list[Structure], markets: pd.DataFrame, quotes: pd.DataFrame,
        cfg: BacktestConfig = BACKTEST, fees: FeeConfig = FEES):
    meta = markets.set_index(["venue", "market_id"])
    results = meta.result.to_dict()
    closes = meta.close_time.to_dict()
    by = {k: g for k, g in quotes.groupby(["venue", "market_id"])}
    spreads, episodes = [], []
    for s in structures:
        ct = [closes.get((leg.venue, leg.market_id)) for leg in s.legs]
        ct = [t for t in ct if pd.notna(t)]
        close = min(ct) if ct else None
        sp, ep = backtest_structure(s, by, results, close, cfg, fees)
        if not sp.empty:
            spreads.append(sp.reset_index(names="ts").assign(kind=s.kind, family=s.family,
                                                             payout=s.payout))
        if not ep.empty:
            episodes.append(ep)
    sp = pd.concat(spreads, ignore_index=True) if spreads else pd.DataFrame()
    ep = pd.concat(episodes, ignore_index=True) if episodes else pd.DataFrame(columns=EPISODE_COLS)
    return sp, ep


def summarize(spreads: pd.DataFrame, episodes: pd.DataFrame, structures: list[Structure],
              results: dict | None = None, cfg: BacktestConfig = BACKTEST) -> dict:
    out = {"structures": len(structures),
           "structures_with_prices": int(spreads.sid.nunique()) if len(spreads) else 0}
    if results is not None:
        paid = [realized_payout(s, results) for s in structures]
        known = [(p, s.payout) for p, s in zip(paid, structures) if p is not None]
        out["structures_settled_as_planned"] = f"{sum(p == q for p, q in known)} of {len(known)}"
    if spreads.empty:
        return out
    out.update({
        "structure_hours": int(len(spreads)),
        "share_hours_gross_gap": round(float((spreads.gross_edge > 0).mean()), 4),
        "share_hours_net_gap": round(float((spreads.net_edge > cfg.min_net_edge).mean()), 4),
        "structures_with_any_net_gap": int(spreads.groupby("sid").net_edge.max()
                                           .gt(cfg.min_net_edge).sum()),
        "median_net_edge_cents": round(float(spreads.net_edge.median() * 100), 2),
        "episodes": int(len(episodes)),
    })
    if len(episodes):
        ep = episodes
        out.update({
            "median_episode_hours": float(ep.hours.median()),
            "max_episode_hours": float(ep.hours.max()),
            "median_peak_edge_cents": round(float(ep.max_edge.median() * 100), 2),
            "median_edge_at_entry_cents": round(float(ep.entry_edge.median() * 100), 2),
            "share_entries_still_profitable": round(float((ep.entry_edge > 0).mean()), 4),
            "expected_pnl_usd": round(float(ep.expected_pnl.sum()), 2),
            "realized_pnl_usd": round(float(pd.to_numeric(ep.realized_pnl).sum()), 2),
            "episodes_not_settled_as_planned": int((ep.resolved_as_planned == False).sum()),  # noqa: E712
            "median_hold_days": round(float(ep.hold_days.median()), 1),
        })
    return out
