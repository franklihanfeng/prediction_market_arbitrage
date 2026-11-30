"""SYNTHETIC demo data. Not market data.

Generates matched Kalshi/Polymarket pairs that share a latent probability, so the whole
pipeline (matching -> spreads -> backtest -> report) can run offline and in CI. The
numbers it produces say nothing about real markets; they only prove the code works.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import finalize_markets, finalize_quotes

PAIRS = [
    # (kalshi question, polymarket question, close, result_k, result_p, kalshi rules, poly rules)
    ("Fed decision in Dec 2025? — Cut 25bps",
     "Fed decreases interest rates by 25 bps after December 2025 meeting?",
     "2025-12-10 19:00", "yes", "yes",
     "Resolves Yes if the Federal Reserve cuts the upper bound by 25bps.",
     "Resolves Yes if the FOMC lowers the target range by 25 bps. Source: Federal Reserve."),
    ("Fed decision in Dec 2025? — Hold",
     "No change in Fed interest rates after December 2025 meeting?",
     "2025-12-10 19:00", "no", "no",
     "Resolves Yes if the Federal Reserve holds rates.",
     "Resolves Yes if the FOMC leaves rates unchanged. Source: Federal Reserve."),
    ("CPI year-over-year in Oct 2025? — Above 3.0%",
     "October 2025 CPI inflation above 3.0%?",
     "2025-11-13 13:30", "no", "no",
     "Per the Bureau of Labor Statistics, unrounded.",
     "Per the Bureau of Labor Statistics release, rounded to one decimal."),
    ("CPI year-over-year in Nov 2025? — Above 2.9%",
     "November 2025 CPI inflation above 2.9%?",
     "2025-12-10 13:30", "yes", "no",   # rounding difference -> settles differently
     "Per the Bureau of Labor Statistics, unrounded.",
     "Per the Bureau of Labor Statistics release, rounded to one decimal."),
    ("US recession in 2025?",
     "US recession in 2025?",
     "2025-12-31 23:59", "no", "no",
     "Per NBER business cycle dating.",
     "Resolves Yes if NBER or two negative GDP quarters (BEA) are reported."),
    ("Fed decision in Jan 2026? — Hold",
     "No change in Fed interest rates after January 2026 meeting?",
     "2026-01-28 19:00", "yes", "yes",
     "Resolves Yes if the Federal Reserve holds rates.",
     "Resolves Yes if the FOMC leaves rates unchanged. Source: Federal Reserve."),
]
DECOYS = [
    ("Fed decreases interest rates by 50+ bps after December 2025 meeting?", "2025-12-10 19:00"),
    ("Will Bitcoin reach $150,000 in December 2025?", "2025-12-31 23:59"),
    ("December 2025 CPI inflation above 3.0%?", "2026-01-13 13:30"),
]


def generate(seed: int = 7, days: int = 45) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    markets, quotes = [], []
    for n, (kq, pq, close, rk, rp, krules, prules) in enumerate(PAIRS):
        close_ts = pd.Timestamp(close, tz="UTC")
        idx = pd.date_range(close_ts - pd.Timedelta(days=days), close_ts, freq="1h",
                            inclusive="left")
        end = 0.97 if rk == "yes" else 0.03
        start = rng.uniform(0.2, 0.8)
        # Latent logit random walk drifting to the eventual outcome.
        steps = rng.normal(0, 0.025, len(idx))
        logit0, logit1 = np.log(start / (1 - start)), np.log(end / (1 - end))
        latent = logit0 + np.cumsum(steps) + np.linspace(0, 1, len(idx)) * (logit1 - logit0)
        prob = 1 / (1 + np.exp(-latent))
        # Kalshi: bid/ask around latent, 1-3c wide.
        k_mid = np.clip(prob + rng.normal(0, 0.004, len(idx)), 0.01, 0.99)
        half = rng.choice([0.005, 0.01, 0.015], len(idx))
        # Polymarket: lags the latent by a few hours and has occasional dislocations.
        lag = int(rng.integers(1, 6))
        p_mid = np.r_[np.full(lag, prob[0]), prob[:-lag]] + rng.normal(0, 0.006, len(idx))
        shocks = rng.random(len(idx)) < 0.004
        p_mid = p_mid + shocks * rng.normal(0, 0.05, len(idx))
        p_mid = np.clip(p_mid, 0.01, 0.99)
        kid, pid = f"SYN-K-{n}", f"0xsyn{n:04d}"
        markets.append({"venue": "kalshi", "market_id": kid, "event_id": f"SYN-EV-{n}",
                        "question": kq, "rules": krules, "close_time": close_ts, "result": rk,
                        "volume": None, "yes_token": None, "no_token": None, "series": "SYN"})
        markets.append({"venue": "polymarket", "market_id": pid, "event_id": f"syn-{n}",
                        "question": pq, "rules": prules,
                        "close_time": close_ts + pd.Timedelta(hours=1), "result": rp,
                        "volume": None, "yes_token": f"tok{n}y", "no_token": f"tok{n}n",
                        "series": None})
        for t, km, h, pm in zip(idx, k_mid, half, p_mid):
            quotes.append({"venue": "kalshi", "market_id": kid, "ts": t,
                           "yes_bid": round(max(km - h, 0.01), 2),
                           "yes_ask": round(min(km + h, 0.99), 2), "price": round(km, 2)})
            quotes.append({"venue": "polymarket", "market_id": pid, "ts": t, "yes_bid": None,
                           "yes_ask": None, "price": round(pm, 3)})
    for m, (q, close) in enumerate(DECOYS):
        markets.append({"venue": "polymarket", "market_id": f"0xdecoy{m}", "event_id": "decoy",
                        "question": q, "rules": "", "close_time": pd.Timestamp(close, tz="UTC"),
                        "result": None, "volume": None, "yes_token": "x", "no_token": "y",
                        "series": None})
    return finalize_markets(markets), finalize_quotes(quotes)
