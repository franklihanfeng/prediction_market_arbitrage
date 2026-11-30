import pytest

from pmarb.config import FeeConfig
from pmarb.fees import kalshi_fee, pair_cost_per_contract, polymarket_fee


def test_kalshi_fee_rounds_up_to_cent():
    assert kalshi_fee(0.50, 1) == 0.02          # 0.0175 -> 0.02
    assert kalshi_fee(0.50, 100) == 1.75        # exact, no float creep to 1.76
    assert kalshi_fee(0.10, 100) == 0.63        # 0.07*100*0.09 = 0.63
    assert kalshi_fee(0.99, 1) == 0.01


def test_fee_is_symmetric_and_zero_at_edges():
    assert kalshi_fee(0.3, 50) == kalshi_fee(0.7, 50)
    assert kalshi_fee(0.0, 10) == 0.0 and kalshi_fee(1.0, 10) == 0.0


def test_polymarket_default_zero_and_configurable():
    assert polymarket_fee(0.5, 100) == 0.0
    cfg = FeeConfig(poly_taker_rate=0.02)
    assert polymarket_fee(0.5, 100, cfg) == pytest.approx(0.5)


def test_pair_cost_includes_fees():
    cost = pair_cost_per_contract(0.40, 0.55, 100)
    assert cost == pytest.approx(0.95 + kalshi_fee(0.40, 100) / 100)


def test_bad_price():
    with pytest.raises(ValueError):
        kalshi_fee(42, 1)  # cents passed by mistake
