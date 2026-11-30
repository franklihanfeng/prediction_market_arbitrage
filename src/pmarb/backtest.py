"""Turn per-bar spreads into trade episodes and summary statistics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import BACKTEST, FEES, BacktestConfig, FeeConfig
from .spreads import pair_spreads

EPISODE_COLS = ["kalshi_id", "poly_id", "start", "end", "bars", "hours", "side", "max_edge",
                "entry_ts", "entry_edge", "entry_cost", "contracts", "expected_pnl",
                "realized_pnl", "hold_days", "annualized_return", "resolved_same"]


def find_episodes(sp: pd.DataFrame, cfg: BacktestConfig = BACKTEST) -> list[tuple[int, int]]:
    """Index ranges [i, j] of consecutive bars with net_edge > min_net_edge."""
    if sp.empty:
        return []
    on = (sp.net_edge > cfg.min_net_edge).to_numpy()
    # Treat a gap in the bar grid (missing quotes) as breaking an episode.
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


def _payout(side: str, k_result: str | None, p_result: str | None) -> float | None:
    if k_result not in ("yes", "no") or p_result not in ("yes", "no"):
        return None
    if side == "A":
        return float(k_result == "yes") + float(p_result == "no")
    return float(k_result == "no") + float(p_result == "yes")


def backtest_pair(kq, pq, kmeta: pd.Series, pmeta: pd.Series, cfg: BacktestConfig = BACKTEST,
                  fees: FeeConfig = FEES) -> tuple[pd.DataFrame, pd.DataFrame]:
    close = min(t for t in (kmeta.close_time, pmeta.close_time) if pd.notna(t)) \
        if pd.notna(kmeta.close_time) or pd.notna(pmeta.close_time) else None
    sp = pair_spreads(kq, pq, close, cfg, fees)
    rows = []
    for a, b in find_episodes(sp, cfg):
        seg = sp.iloc[a:b + 1]
        e = min(a + cfg.execution_lag_bars, len(sp) - 1)
        bar = sp.iloc[e]
        side = seg.side.iloc[0]
        # Execute the trade that was signalled, at the (possibly worse) next-bar prices.
        edge = bar.net_a if side == "A" else bar.net_b
        cost = 1 - edge
        payout = _payout(side, kmeta.result, pmeta.result)
        realized = None if payout is None else (payout - cost) * cfg.contracts
        hold = (close - sp.index[e]).total_seconds() / 86400 if close is not None else np.nan
        ann = (edge / cost) * 365 / hold if hold and hold > 0 and cost > 0 else np.nan
        rows.append({
            "kalshi_id": kmeta.market_id, "poly_id": pmeta.market_id,
            "start": seg.index[0], "end": seg.index[-1], "bars": len(seg),
            "hours": len(seg) * pd.Timedelta(cfg.bar).total_seconds() / 3600,
            "side": side, "max_edge": seg.net_edge.max(), "entry_ts": sp.index[e],
            "entry_edge": edge, "entry_cost": cost, "contracts": cfg.contracts,
            "expected_pnl": edge * cfg.contracts, "realized_pnl": realized,
            "hold_days": hold, "annualized_return": ann,
            "resolved_same": None if payout is None else payout == 1.0,
        })
    sp = sp.assign(kalshi_id=kmeta.market_id, poly_id=pmeta.market_id)
    return sp, pd.DataFrame(rows, columns=EPISODE_COLS)


def run(matches: pd.DataFrame, markets: pd.DataFrame, quotes: pd.DataFrame,
        cfg: BacktestConfig = BACKTEST, fees: FeeConfig = FEES):
    meta = markets.set_index(["venue", "market_id"])
    by = {k: g for k, g in quotes.groupby(["venue", "market_id"])}
    spreads, episodes = [], []
    for m in matches.itertuples():
        kq, pq = by.get(("kalshi", m.kalshi_id)), by.get(("polymarket", m.poly_id))
        if kq is None or pq is None:
            continue
        km = meta.loc[("kalshi", m.kalshi_id)].copy()
        km["market_id"] = m.kalshi_id
        pm = meta.loc[("polymarket", m.poly_id)].copy()
        pm["market_id"] = m.poly_id
        sp, ep = backtest_pair(kq, pq, km, pm, cfg, fees)
        if not sp.empty:
            spreads.append(sp.reset_index(names="ts"))
        if not ep.empty:
            episodes.append(ep)
    sp = pd.concat(spreads, ignore_index=True) if spreads else pd.DataFrame()
    ep = pd.concat(episodes, ignore_index=True) if episodes else pd.DataFrame(columns=EPISODE_COLS)
    return sp, ep


def summarize(spreads: pd.DataFrame, episodes: pd.DataFrame, cfg: BacktestConfig = BACKTEST) -> dict:
    if spreads.empty:
        return {"pairs_with_data": 0}
    by_pair = spreads.groupby(["kalshi_id", "poly_id"])
    gross_on = (spreads.gross_edge > 0).mean()
    net_on = (spreads.net_edge > cfg.min_net_edge).mean()
    out = {
        "pairs_with_data": int(by_pair.ngroups),
        "bars": int(len(spreads)),
        "share_bars_gross_gap": round(float(gross_on), 4),
        "share_bars_net_gap": round(float(net_on), 4),
        "pairs_with_any_net_gap": int(by_pair.net_edge.max().gt(cfg.min_net_edge).sum()),
        "episodes": int(len(episodes)),
    }
    if len(episodes):
        ep = episodes
        out.update({
            "median_episode_hours": float(ep.hours.median()),
            "mean_episode_hours": round(float(ep.hours.mean()), 2),
            "median_max_edge_cents": round(float(ep.max_edge.median() * 100), 2),
            "median_entry_edge_cents": round(float(ep.entry_edge.median() * 100), 2),
            "share_entries_still_profitable": round(float((ep.entry_edge > 0).mean()), 4),
            "expected_pnl_usd": round(float(ep.expected_pnl.sum()), 2),
            "realized_pnl_usd": round(float(pd.to_numeric(ep.realized_pnl).sum()), 2),
            "episodes_resolved_differently": int((ep.resolved_same == False).sum()),  # noqa: E712
            "median_hold_days": round(float(ep.hold_days.median()), 1),
        })
    return out
