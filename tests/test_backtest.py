import pandas as pd
import pytest

from pmarb import backtest, synthetic
from pmarb.config import BacktestConfig, FeeConfig
from pmarb.fees import kalshi_fee
from pmarb.matching import match_markets
from pmarb.structures import Leg, Structure, pairs_from_matches, structure_spreads

CFG = BacktestConfig(bar="1h", poly_half_spread=0.01, poly_smoothing_bars=1, contracts=100,
                     execution_lag_bars=0)
FEES = FeeConfig()


def quotes(prices, bids=None, asks=None, start="2025-01-01"):
    ts = pd.date_range(start, periods=len(prices), freq="1h", tz="UTC")
    return pd.DataFrame({"ts": ts, "yes_bid": bids or [None] * len(prices),
                         "yes_ask": asks or [None] * len(prices), "price": prices}).astype(
        {"yes_bid": float, "yes_ask": float, "price": float})


def pair(side_k="yes"):
    side_p = "no" if side_k == "yes" else "yes"
    return Structure("t", "direct", "f", (Leg("kalshi", "K", side_k), Leg("polymarket", "P", side_p)), 1.0)


def test_direct_spread_math():
    q = {("kalshi", "K"): quotes([0.41], bids=[0.40], asks=[0.42]),
         ("polymarket", "P"): quotes([0.50])}
    a = structure_spreads(pair("yes"), q, cfg=CFG, fees=FEES).iloc[0]
    # YES Kalshi at 0.42 + NO Polymarket at 1 - 0.50 + 0.01 = 0.93 -> gross 7c
    assert a.gross_edge == pytest.approx(0.07)
    assert a.net_edge == pytest.approx(0.07 - kalshi_fee(0.42, 100) / 100)
    b = structure_spreads(pair("no"), q, cfg=CFG, fees=FEES).iloc[0]
    # NO Kalshi at 1 - 0.40 + YES Polymarket at 0.51 = 1.11 -> gross -11c
    assert b.gross_edge == pytest.approx(-0.11)


def test_fees_can_erase_a_gross_gap():
    q = {("kalshi", "K"): quotes([0.5], bids=[0.495], asks=[0.50]),
         ("polymarket", "P"): quotes([0.515])}   # NO costs 0.495 -> total 0.995
    r = structure_spreads(pair("yes"), q, cfg=CFG, fees=FEES).iloc[0]
    assert r.gross_edge > 0 > r.net_edge


def test_empty_book_side_is_not_tradable():
    q = {("kalshi", "K"): quotes([0.5], bids=[0.0], asks=[0.0]),
         ("polymarket", "P"): quotes([0.5])}
    assert structure_spreads(pair("no"), q, cfg=CFG, fees=FEES).empty


def test_polymarket_seconds_offset_stays_in_its_bar():
    ts = pd.to_datetime(["2025-01-01 13:00:19"], utc=True)
    pq = pd.DataFrame({"ts": ts, "yes_bid": [float("nan")], "yes_ask": [float("nan")],
                       "price": [0.5]})
    q = {("kalshi", "K"): quotes([0.5], bids=[0.49], asks=[0.51], start="2025-01-01 13:00"),
         ("polymarket", "P"): pq}
    sp = structure_spreads(pair("yes"), q, cfg=CFG, fees=FEES)
    assert list(sp.index) == [pd.Timestamp("2025-01-01 13:00", tz="UTC")]


def test_trailing_median_ignores_one_bar_spike():
    cfg = BacktestConfig(poly_smoothing_bars=3, poly_half_spread=0.0, execution_lag_bars=0)
    q = {("kalshi", "K"): quotes([0.5] * 5, bids=[0.04] * 5, asks=[0.05] * 5),
         ("polymarket", "P"): quotes([0.03, 0.03, 0.31, 0.03, 0.03])}
    s = Structure("t", "direct", "f", (Leg("kalshi", "K", "no"), Leg("polymarket", "P", "yes")), 1.0)
    sp = structure_spreads(s, q, cfg=cfg, fees=FEES)
    assert sp.leg1.max() == pytest.approx(0.03)


def test_episode_detection_breaks_on_grid_gaps():
    idx = pd.to_datetime(["2025-01-01 00:00", "2025-01-01 01:00", "2025-01-01 05:00",
                          "2025-01-01 06:00", "2025-01-01 07:00"], utc=True)
    sp = pd.DataFrame({"net_edge": [0.01, 0.02, 0.01, -0.01, 0.03]}, index=idx)
    assert backtest.find_episodes(sp, CFG) == [(0, 1), (2, 2), (4, 4)]


def test_realized_payout_uses_each_venues_settlement():
    s = pair("yes")
    assert backtest.realized_payout(s, {("kalshi", "K"): "yes", ("polymarket", "P"): "no"}) == 2.0
    assert backtest.realized_payout(s, {("kalshi", "K"): "no", ("polymarket", "P"): "yes"}) == 0.0
    assert backtest.realized_payout(s, {("kalshi", "K"): "yes"}) is None


def test_synthetic_end_to_end():
    markets, q = synthetic.generate(seed=1, days=10)
    m = match_markets(markets[markets.venue == "kalshi"], markets[markets.venue == "polymarket"])
    assert len(m) == len(synthetic.PAIRS)
    structs = pairs_from_matches(m)
    sp, ep = backtest.run(structs, markets, q, BacktestConfig(), FeeConfig())
    results = markets.set_index(["venue", "market_id"]).result.to_dict()
    s = backtest.summarize(sp, ep, structs, results)
    assert s["structures_with_prices"] == 2 * len(synthetic.PAIRS)
    assert 0 <= s["share_hours_net_gap"] <= s["share_hours_gross_gap"] <= 1
