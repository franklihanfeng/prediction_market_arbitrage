"""Central configuration. Every assumption that moves the results lives here."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SAMPLE_DIR = DATA_DIR / "sample"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"

KALSHI_BASE = "https://api.elections.kalshi.com/trade-api/v2"
POLY_GAMMA_BASE = "https://gamma-api.polymarket.com"
POLY_CLOB_BASE = "https://clob.polymarket.com"


@dataclass
class FeeConfig:
    # Kalshi taker fee: ceil_to_cent(rate * contracts * P * (1 - P)).
    # 0.07 is the general rate; some index series use 0.035. Check kalshi.com/fee-schedule.
    kalshi_taker_rate: float = 0.07
    # Polymarket: most markets historically charged no trading fee; some categories now
    # carry a taker fee. Modelled with the same P*(1-P) shape; set per your markets.
    poly_taker_rate: float = 0.0
    # Fixed per-round-trip cost in dollars (e.g. on-chain/withdrawal costs), spread over
    # the position size.
    fixed_cost_usd: float = 0.0


@dataclass
class BacktestConfig:
    bar: str = "1h"                  # resampling grid for both venues
    max_staleness: str = "6h"        # drop a venue's quote if older than this
    # Polymarket's public price history is a single price, not a bid/ask. We assume you
    # pay this many dollars above it to buy either side (half the quoted spread).
    poly_half_spread: float = 0.01
    # Trailing median over this many bars of the Polymarket price (1 = raw prints).
    poly_smoothing_bars: int = 3
    # Kalshi candles do give bid/ask; if only a last price exists we use this instead.
    kalshi_half_spread_fallback: float = 0.01
    min_net_edge: float = 0.0        # dollars per $1 payout required to count a gap
    contracts: int = 100             # assumed fill size per episode (no historical depth)
    execution_lag_bars: int = 1      # trade on the bar after the gap is seen
    min_episode_bars: int = 1


@dataclass
class MatchConfig:
    min_text_score: float = 0.30     # char n-gram TF-IDF cosine to consider a pair
    max_close_gap_days: float = 3.0  # resolution dates must be this close
    # Kalshi series to pull. Fed decisions, CPI and a few macro/political series that
    # Polymarket also lists. Extend freely.
    kalshi_series: list[str] = field(default_factory=lambda: [
        "KXFEDDECISION", "KXFED", "KXCPIYOY", "KXCPI", "KXCPICORE", "KXCPICOREYOY",
        "KXRECSSNBER", "KXGDP",
    ])
    # Keywords used to pull candidate markets from Polymarket's Gamma API.
    poly_keywords: list[str] = field(default_factory=lambda: [
        "fed", "interest rate", "fomc", "cpi", "inflation", "recession", "gdp",
    ])


FEES = FeeConfig()
BACKTEST = BacktestConfig()
MATCH = MatchConfig()
