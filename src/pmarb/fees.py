"""Venue fee models. Prices are in dollars per contract paying $1."""

from __future__ import annotations

import math

from .config import FEES, FeeConfig


def _ceil_cent(x: float) -> float:
    # Guard against float noise (0.07 * 100 * 0.25 = 1.7500000000000002).
    return math.ceil(round(x * 100, 6)) / 100


def kalshi_fee(price: float, contracts: int = 1, cfg: FeeConfig = FEES) -> float:
    """Total Kalshi taker fee in dollars for one order, rounded up to the cent."""
    if contracts <= 0:
        return 0.0
    _check_price(price)
    return _ceil_cent(cfg.kalshi_taker_rate * contracts * price * (1 - price))


def polymarket_fee(price: float, contracts: int = 1, cfg: FeeConfig = FEES) -> float:
    """Total Polymarket taker fee in dollars (0 by default, see FeeConfig)."""
    if contracts <= 0 or cfg.poly_taker_rate == 0:
        return 0.0
    _check_price(price)
    return cfg.poly_taker_rate * contracts * price * (1 - price)


def pair_cost_per_contract(kalshi_price: float, poly_price: float, contracts: int,
                           cfg: FeeConfig = FEES) -> float:
    """All-in cost per contract of buying one leg on each venue (prices + fees)."""
    fees = (kalshi_fee(kalshi_price, contracts, cfg) + polymarket_fee(poly_price, contracts, cfg)
            + cfg.fixed_cost_usd)
    return kalshi_price + poly_price + fees / contracts


def _check_price(p: float) -> None:
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"price must be in [0, 1] dollars, got {p}")
