"""Fee-adjusted cross-venue spreads for one matched pair.

For a pair (Kalshi market K, Polymarket market P) that pay on the same outcome there are
two locked-in trades:
    A: buy YES on Kalshi at K's yes ask + buy NO on Polymarket at (1 - P's yes bid)
    B: buy NO on Kalshi at (1 - K's yes bid) + buy YES on Polymarket at P's yes ask
Exactly one leg pays $1 if both venues resolve the same way, so the edge per contract is
    net_edge = 1 - (leg prices + fees per contract)
A gap only counts when net_edge > min_net_edge.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import BACKTEST, FEES, BacktestConfig, FeeConfig


def _bars(freq: str, span: str) -> int:
    return max(1, int(pd.Timedelta(span) / pd.Timedelta(freq)))


def _resample(q: pd.DataFrame, cfg: BacktestConfig) -> pd.DataFrame:
    q = q.set_index("ts")[["yes_bid", "yes_ask", "price"]].sort_index()
    r = q.resample(cfg.bar, label="right", closed="right").last()
    return r.ffill(limit=_bars(cfg.bar, cfg.max_staleness))


def kalshi_fee_vec(price: np.ndarray, contracts: int, fees: FeeConfig) -> np.ndarray:
    raw = fees.kalshi_taker_rate * contracts * price * (1 - price)
    return np.ceil(np.round(raw * 100, 6)) / 100 / contracts


def poly_fee_vec(price: np.ndarray, contracts: int, fees: FeeConfig) -> np.ndarray:
    return fees.poly_taker_rate * price * (1 - price) + 0 * contracts


def pair_spreads(kq: pd.DataFrame, pq: pd.DataFrame, close_time: pd.Timestamp | None = None,
                 cfg: BacktestConfig = BACKTEST, fees: FeeConfig = FEES) -> pd.DataFrame:
    """Return one row per bar with both trades' costs, gross and net edges."""
    if kq.empty or pq.empty:
        return pd.DataFrame()
    k, p = _resample(kq, cfg), _resample(pq, cfg)
    df = k.join(p, how="inner", lsuffix="_k", rsuffix="_p")
    if close_time is not None and pd.notna(close_time):
        df = df[df.index < close_time]

    hk, hp = cfg.kalshi_half_spread_fallback, cfg.poly_half_spread
    k_ask = df.yes_ask_k.fillna(df.price_k + hk)
    k_bid = df.yes_bid_k.fillna(df.price_k - hk)
    p_ask = df.yes_ask_p.fillna(df.price_p + hp)
    p_bid = df.yes_bid_p.fillna(df.price_p - hp)
    out = pd.DataFrame(index=df.index)
    out["k_bid"], out["k_ask"] = k_bid.clip(0, 1), k_ask.clip(0, 1)
    out["p_bid"], out["p_ask"] = p_bid.clip(0, 1), p_ask.clip(0, 1)
    out["p_mid"] = df.price_p
    # Leg prices for each trade.
    a_k, a_p = out.k_ask, 1 - out.p_bid        # A: YES Kalshi + NO Polymarket
    b_k, b_p = 1 - out.k_bid, out.p_ask        # B: NO Kalshi + YES Polymarket
    n = cfg.contracts
    per = fees.fixed_cost_usd / n
    out["gross_a"] = 1 - (a_k + a_p)
    out["gross_b"] = 1 - (b_k + b_p)
    out["fee_a"] = kalshi_fee_vec(a_k.values, n, fees) + poly_fee_vec(a_p.values, n, fees) + per
    out["fee_b"] = kalshi_fee_vec(b_k.values, n, fees) + poly_fee_vec(b_p.values, n, fees) + per
    out["net_a"] = out.gross_a - out.fee_a
    out["net_b"] = out.gross_b - out.fee_b
    out["side"] = np.where(out.net_a >= out.net_b, "A", "B")
    out["net_edge"] = out[["net_a", "net_b"]].max(axis=1)
    out["gross_edge"] = np.where(out.side == "A", out.gross_a, out.gross_b)
    out["cost"] = 1 - out.net_edge
    # A quote of 0 means "no offer"; such bars are not tradable.
    valid = (out.k_ask > 0) & (out.k_bid < 1) & out.p_mid.between(0, 1)
    return out[valid].dropna(subset=["net_edge"])
