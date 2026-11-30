import pandas as pd
import pytest

from pmarb import backtest, synthetic
from pmarb.config import BacktestConfig, FeeConfig
from pmarb.fees import kalshi_fee
from pmarb.spreads import pair_spreads

CFG = BacktestConfig(bar="1h", poly_half_spread=0.01, contracts=100, execution_lag_bars=0)


def quotes(venue, prices, bids=None, asks=None, start="2025-01-01"):
    ts = pd.date_range(start, periods=len(prices), freq="1h", tz="UTC")
    return pd.DataFrame({"venue": venue, "market_id": "x", "ts": ts,
                         "yes_bid": bids or [None] * len(prices),
                         "yes_ask": asks or [None] * len(prices), "price": prices}).astype(
        {"yes_bid": float, "yes_ask": float})


def test_spread_math():
    kq = quotes("kalshi", [0.41], bids=[0.40], asks=[0.42])
    pq = quotes("polymarket", [0.50])
    sp = pair_spreads(kq, pq, cfg=CFG)
    row = sp.iloc[0]
    # A: YES Kalshi 0.42 + NO Poly (1 - 0.49) = 0.93 -> gross 0.07
    assert row.gross_a == pytest.approx(0.07)
    assert row.net_a == pytest.approx(0.07 - kalshi_fee(0.42, 100) / 100)
    # B: NO Kalshi 0.60 + YES Poly 0.51 = 1.11 -> gross -0.11
    assert row.gross_b == pytest.approx(-0.11)
    assert row.side == "A" and row.net_edge == pytest.approx(row.net_a)


def test_no_gap_when_prices_agree():
    kq = quotes("kalshi", [0.5] * 5, bids=[0.49] * 5, asks=[0.51] * 5)
    pq = quotes("polymarket", [0.5] * 5)
    sp = pair_spreads(kq, pq, cfg=CFG)
    assert (sp.net_edge < 0).all()


def test_fees_can_erase_a_gross_gap():
    kq = quotes("kalshi", [0.5], bids=[0.495], asks=[0.50])
    pq = quotes("polymarket", [0.515])  # bid 0.505 -> A costs 0.995, gross +0.5c
    sp = pair_spreads(kq, pq, cfg=CFG)
    assert sp.gross_edge.iloc[0] > 0 > sp.net_edge.iloc[0]


def test_episode_detection_breaks_on_grid_gaps():
    idx = pd.to_datetime(["2025-01-01 00:00", "2025-01-01 01:00", "2025-01-01 05:00",
                          "2025-01-01 06:00", "2025-01-01 07:00"], utc=True)
    sp = pd.DataFrame({"net_edge": [0.01, 0.02, 0.01, -0.01, 0.03]}, index=idx)
    assert backtest.find_episodes(sp, CFG) == [(0, 1), (2, 2), (4, 4)]


def test_payout():
    assert backtest._payout("A", "yes", "yes") == 1.0
    assert backtest._payout("A", "no", "yes") == 0.0      # both legs lose
    assert backtest._payout("B", "no", "yes") == 2.0      # both legs win
    assert backtest._payout("A", None, "yes") is None


def test_synthetic_end_to_end():
    markets, q = synthetic.generate(seed=1, days=10)
    from pmarb.matching import match_markets
    m = match_markets(markets[markets.venue == "kalshi"], markets[markets.venue == "polymarket"])
    assert len(m) == len(synthetic.PAIRS)
    sp, ep = backtest.run(m, markets, q, BacktestConfig(), FeeConfig())
    s = backtest.summarize(sp, ep)
    assert s["pairs_with_data"] == len(synthetic.PAIRS)
    assert 0 <= s["share_bars_net_gap"] <= s["share_bars_gross_gap"] <= 1
