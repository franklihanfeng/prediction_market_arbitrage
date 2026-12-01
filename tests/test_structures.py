import math

import pandas as pd

from pmarb.contracts import INF, parse_kalshi, parse_markets, parse_polymarket
from pmarb.structures import build_structures, payout_profile

CT = pd.Timestamp("2026-10-15", tz="UTC")


def test_kalshi_threshold_is_strictly_above():
    c = parse_kalshi("KXCPIYOY-26SEP-T3.7", "Will CPI be above 3.7%?", CT)
    assert (c.family.indicator, c.family.period, c.lo, c.hi) == ("cpi_yoy", "2026-09", 38, INF)


def test_kalshi_fed_codes():
    c = parse_kalshi("KXFEDDECISION-26OCT-C25", "Cut 25bps", CT)
    assert (c.family.indicator, c.lo, c.hi) == ("fed_decision", -1, -1)
    assert parse_kalshi("KXFEDDECISION-26OCT-H26", "", CT).lo == 2


def test_polymarket_brackets():
    exact = parse_polymarket("p1", "Will annual inflation be 3.7% in September?", CT)
    assert (exact.family.period, exact.lo, exact.hi) == ("2026-09", 37, 37)
    top = parse_polymarket("p2", "Will annual inflation be 4.0% or more in September?", CT)
    assert (top.lo, top.hi) == (40, INF)
    gdp = parse_polymarket("p3", "Will US GDP growth in Q3 2026 be between 2.5% and 3.0%?", CT)
    assert (gdp.lo, gdp.hi) == (25, 29)   # a boundary value goes to the higher bracket


def test_headline_and_core_are_different_families():
    core = parse_polymarket("p", "Will Core CPI MoM be 0.2% in September?", CT)
    head = parse_kalshi("KXCPI-26SEP-T0.2", "Will CPI rise more than 0.2%?", CT)
    assert core.family != head.family


def test_other_countries_are_excluded():
    assert parse_polymarket("p", "Will Mexico GDP growth in Q3 2026 be 1.0% or more?", CT) is None


def test_fed_polymarket():
    c = parse_polymarket("p", "Fed decreases interest rates by 25 bps after October 2026 meeting?", CT)
    assert (c.family.period, c.lo, c.hi) == ("2026-10", -1, -1)
    assert parse_polymarket("q", "No change in Fed interest rates after October 2026 meeting?",
                            CT).lo == 0


def _markets(rows):
    return pd.DataFrame(rows, columns=["venue", "market_id", "question", "close_time"])


def test_build_structures_all_shapes_and_payouts():
    m = _markets([
        ("kalshi", "KXCPIYOY-26SEP-T3.6", "", CT),
        ("kalshi", "KXCPIYOY-26SEP-T3.7", "", CT),
        ("kalshi", "KXCPIYOY-26SEP-T3.9", "", CT),
        ("polymarket", "exact", "Will annual inflation be 3.7% in September?", CT),
        ("polymarket", "top", "Will annual inflation be 4.0% or more in September?", CT),
        ("polymarket", "low", "Will annual inflation be 3.6% or less in September?", CT),
    ])
    structs = build_structures(parse_markets(m))
    kinds = sorted({s.kind for s in structs})
    assert kinds == ["complement", "direct", "ladder"]
    for s in structs:
        finite = [b for leg in s.legs for b in (leg.lo, leg.hi) if not math.isinf(b)]
        assert payout_profile(s.legs, min(finite), max(finite)) == {s.payout}
    ladder = {s.sid[-1]: s for s in structs if s.kind == "ladder"}
    assert ladder["A"].payout == 2.0 and ladder["B"].payout == 1.0


def test_offset_grids_give_no_structure():
    # Kalshi "> 2.5%" = [26, inf); Polymarket "between 2.5 and 3.0" = [25, 29]: no exact lock.
    m = _markets([("kalshi", "KXGDP-26OCT30-T2.5", "Will real GDP grow more than 2.5% in Q3 2026?", CT),
                  ("polymarket", "g", "Will US GDP growth in Q3 2026 be between 2.5% and 3.0%?", CT)])
    assert build_structures(parse_markets(m)) == []


def test_country_named_only_in_rules_is_excluded():
    q = "Will annual inflation increase by less than 24% in December?"
    rules = "This is a market about Argentinian inflation over the 12-month period ending December 2025"
    assert parse_polymarket("p", q, CT, rules) is None
