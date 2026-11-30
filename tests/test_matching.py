import pandas as pd

from pmarb.matching import canonical, extract_key, match_markets
from pmarb.schema import finalize_markets


def mk(venue, mid, q, close, rules="", result=None):
    return {"venue": venue, "market_id": mid, "event_id": None, "question": q, "rules": rules,
            "close_time": close, "result": result, "volume": None, "yes_token": None,
            "no_token": None, "series": None}


def test_key_units_and_years():
    k = extract_key("Fed decision in Dec 2025? — Cut 25bps")
    assert k.topic == "fed" and k.direction == "cut" and k.numbers == (0.25,)
    assert extract_key("Fed decreases interest rates by 25 bps after December 2025 meeting?") == k
    assert extract_key("CPI year-over-year in Oct 2025? — Above 3.0%").numbers == (3.0,)


def test_canonical_maps_synonyms():
    assert "cut" in canonical("Fed decreases interest rates")
    assert "december" in canonical("Dec 2025")


def test_match_pairs_and_rejects_decoys():
    rows = [
        mk("kalshi", "K1", "Fed decision in Dec 2025? — Cut 25bps", "2025-12-10T19:00Z"),
        mk("kalshi", "K2", "CPI year-over-year in Oct 2025? — Above 3.0%", "2025-11-13T13:30Z",
           "Bureau of Labor Statistics, unrounded"),
        mk("polymarket", "P1", "Fed decreases interest rates by 25 bps after December 2025 meeting?",
           "2025-12-10T20:00Z"),
        mk("polymarket", "P2", "Fed decreases interest rates by 50+ bps after December 2025 meeting?",
           "2025-12-10T20:00Z"),
        mk("polymarket", "P3", "October 2025 CPI inflation above 3.0%?", "2025-11-13T14:00Z",
           "Bureau of Labor Statistics, rounded to one decimal"),
        mk("polymarket", "P4", "December 2025 CPI inflation above 3.0%?", "2026-01-13T14:00Z"),
    ]
    m = finalize_markets(rows)
    out = match_markets(m[m.venue == "kalshi"], m[m.venue == "polymarket"])
    pairs = set(zip(out.kalshi_id, out.poly_id))
    assert pairs == {("K1", "P1"), ("K2", "P3")}
    assert "rounding_rule_differs" in out.set_index("kalshi_id").loc["K2", "flags"]


def test_resolved_differently_flag():
    rows = [mk("kalshi", "K", "US recession in 2025?", "2025-12-31T23:00Z", result="yes"),
            mk("polymarket", "P", "US recession in 2025?", "2025-12-31T23:00Z", result="no")]
    m = finalize_markets(rows)
    out = match_markets(m[m.venue == "kalshi"], m[m.venue == "polymarket"])
    assert "RESOLVED_DIFFERENTLY" in out["flags"].iloc[0]


def test_empty_inputs():
    assert match_markets(pd.DataFrame(), pd.DataFrame()).empty
