"""Tests for the four research studies. Simulations check that each estimator recovers a
known answer; the rest pin down formulas and plumbing."""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from pmarb import calibration, discovery, events, fedwatch, limits, llm_match
from pmarb.research_fetch import parse_yahoo_chart

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------- study 1 helpers


def simulate_pair(leader: str, n: int = 3000, speed: float = 0.4, seed: int = 0):
    """Efficient price m_t; the leader quotes m_t, the follower closes `speed` of its gap
    to the leader's previous price each bar."""
    rng = np.random.default_rng(seed)
    m = 0.5 + np.cumsum(rng.normal(0, 0.01, n))
    lead = m + rng.normal(0, 0.002, n)
    fol = np.empty(n)
    fol[0] = lead[0]
    for t in range(1, n):
        fol[t] = fol[t - 1] + speed * (lead[t - 1] - fol[t - 1]) + rng.normal(0, 0.002)
    idx = pd.date_range("2026-01-01", periods=n, freq="1h", tz="UTC")
    pk, pp = (lead, fol) if leader == "kalshi" else (fol, lead)
    return pd.DataFrame({"p_k": pk, "p_p": pp, "gap": pk - pp}, index=idx)


@pytest.mark.parametrize("leader,lo,hi", [("kalshi", 0.8, 1.01), ("poly", -0.01, 0.2)])
def test_component_and_information_share_find_the_leader(leader, lo, hi):
    r = discovery.vecm_shares(simulate_pair(leader))
    assert lo <= r["cs_k"] <= hi
    assert lo <= r["is_k_mid"] <= hi


def test_granger_direction():
    g = discovery.granger(simulate_pair("poly"))
    assert g["p_poly_to_kalshi"] < 1e-6
    assert g["p_kalshi_to_poly"] > g["p_poly_to_kalshi"]


def test_gap_half_life_matches_ar1():
    rng = np.random.default_rng(1)
    phi, n = 0.8, 20000
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + rng.normal()
    r = discovery.gap_half_life(pd.Series(x, index=pd.date_range("2026", periods=n, freq="1h")))
    assert r["half_life_bars"] == pytest.approx(math.log(0.5) / math.log(phi), rel=0.05)


def test_event_window_measures_who_moves_first():
    idx = pd.date_range("2026-09-11 06:00", periods=40, freq="1h", tz="UTC")
    ev_ts = pd.Timestamp("2026-09-11 12:30", tz="UTC")
    after = idx >= ev_ts
    p_p = np.where(after, 0.8, 0.5)                          # Polymarket jumps at once
    p_k = np.where(idx >= ev_ts + pd.Timedelta("3h"), 0.8, 0.5)   # Kalshi 3 bars later
    df = pd.DataFrame({"p_k": p_k, "p_p": p_p, "gap": p_k - p_p}, index=idx)
    cal = pd.DataFrame({"event": ["cpi"], "ts": [ev_ts]})
    ev = discovery.event_windows({"x": df}, cal, horizon=12)
    f = discovery.first_to_half(ev).iloc[0]
    assert f.bars_poly < f.bars_kalshi


def test_calendar_merges_seed_and_kalshi_close_times():
    m = pd.DataFrame({"venue": ["kalshi"], "market_id": ["KXCPIYOY-26AUG-T2.9"],
                      "close_time": [pd.Timestamp("2026-09-11 12:29", tz="UTC")]})
    cal = events.calendar(m)
    cpi = cal[(cal.event == "cpi") & (cal.ts.dt.date == pd.Timestamp("2026-09-11").date())]
    assert len(cpi) == 1     # the seed row and the Kalshi-implied row are the same release
    fomc = cal[cal.event == "fomc"].ts.dt.tz_convert(events.ET)
    assert (fomc.dt.hour == 14).all()


# ------------------------------------------------------------------------- study 2


def test_threshold_ar_detects_faster_decay_outside_band():
    rng = np.random.default_rng(2)
    rows = []
    for pid in range(8):
        g, gaps = 0.0, []
        for _ in range(800):
            phi = 0.95 if abs(g) <= 3 else 0.6
            g = phi * g + rng.normal(0, 1.2)
            gaps.append(g)
        d = pd.DataFrame({"pid": f"p{pid}", "gap_c": gaps})
        d["outside"] = (d.gap_c.abs() > 3).astype(float)
        d["gap_lag_c"] = d.gap_c.shift(1)
        d["outside_lag"] = d.outside.shift(1)
        rows.append(d)
    r = limits.threshold_ar(pd.concat(rows), n_boot=200)
    assert r["phi_outside"] < r["phi_inside"]
    assert r["p_outside_not_faster"] < 0.05


# ------------------------------------------------------------------------- study 3


def test_scores_known_values():
    p, y = np.array([0.9, 0.2]), np.array([1.0, 0.0])
    assert calibration.brier(p, y) == pytest.approx((0.01 + 0.04) / 2)
    assert calibration.log_loss(p, y) == pytest.approx(-(math.log(0.9) + math.log(0.8)) / 2)


def test_murphy_decomposition_is_exact_when_bins_are_constant():
    rng = np.random.default_rng(3)
    p = rng.choice([0.05, 0.25, 0.55, 0.85], 4000)
    y = (rng.random(4000) < p * 0.9 + 0.05).astype(float)
    m = calibration.murphy(p, y)
    assert calibration.brier(p, y) == pytest.approx(
        m["reliability"] - m["resolution"] + m["uncertainty"], abs=1e-9)


def test_fedwatch_single_meeting_math():
    # Hold at 4.33 before; the market prices a 17bp cut at a meeting on the 17th of a 30-day
    # month: R_m = 17/30*4.33 + 13/30*(4.33 - 0.17)
    mt = pd.Timestamp("2026-09-17")
    rm = 17 / 30 * 4.33 + 13 / 30 * (4.33 - 0.17)
    mv = fedwatch.implied_move_bp(mt, 100 - 4.33, 100 - rm, None)
    assert mv == pytest.approx(-17, abs=1e-6)
    probs = fedwatch.step_probs(mv)
    assert probs[-1] == pytest.approx(0.68) and probs[0] == pytest.approx(0.32)


def test_fedwatch_late_month_meeting_uses_next_contract():
    mt = pd.Timestamp("2026-10-28")       # 3 days left: use November's contract
    mv = fedwatch.implied_move_bp(mt, 100 - 4.08, 99.0, 100 - 3.93)
    assert mv == pytest.approx(-15, abs=1e-6)


def test_meeting_probs_end_to_end():
    fut = pd.DataFrame({"date": ["2026-09-01"] * 3, "year": [2026] * 3, "month": [8, 9, 10],
                        "settle": [100 - 4.33, 100 - (17 / 30 * 4.33 + 13 / 30 * 4.08),
                                   100 - 4.08]})
    mp = fedwatch.meeting_probs(fut, [pd.Timestamp("2026-09-17")])
    cut = fedwatch.prob_of_interval(mp, -1, -1).prob.iloc[0]
    assert cut == pytest.approx(1.0)


def test_yahoo_chart_parser():
    payload = {"chart": {"result": [{"timestamp": [1788000000, 1788086400],
                                     "indicators": {"quote": [{"close": [95.9, None]}]}}]}}
    df = parse_yahoo_chart(payload, 2026, 9)
    assert len(df) == 1 and df.settle.iloc[0] == 95.9 and df.month.iloc[0] == 9


# ------------------------------------------------------------------------- study 4


def _markets():
    ct = pd.Timestamp("2026-10-14 12:29", tz="UTC")
    rows = [
        ("kalshi", "KXCPIYOY-26SEP-T3.6", "Will CPI be above 3.6% in September 2026?", "yes"),
        ("kalshi", "KXCPIYOY-26SEP-T3.7", "Will CPI be above 3.7% in September 2026?", "no"),
        ("polymarket", "p37", "Will annual inflation be 3.7% in September?", "yes"),
        ("polymarket", "p40", "Will annual inflation be 4.0% or more in September?", "no"),
    ]
    return pd.DataFrame([{"venue": v, "market_id": i, "event_id": None, "question": q,
                          "rules": f"Resolves on BLS CPI-U YoY. {q}", "close_time": ct,
                          "result": r, "volume": 1000.0, "yes_token": None, "no_token": None,
                          "series": None} for v, i, q, r in rows])


def test_candidates_and_parser_gold():
    m = _markets()
    c = llm_match.candidates(m, k=5)
    assert len(c) == 4
    g = llm_match.gold(m, c, Path("/nonexistent.csv")).set_index(["kalshi_id", "poly_id"])
    # "above 3.6%" = ticks [37, inf); "4.0% or more" = [40, inf): different outcome sets
    assert g.loc[("KXCPIYOY-26SEP-T3.6", "p40"), "label"] == "different"
    assert (g.label == "same").sum() == 0


def test_prf_requires_the_right_direction():
    t = pd.Series(["same", "opposite", "different", "different"])
    p = pd.Series(["opposite", "opposite", "same", "different"])
    r = llm_match.prf(t, p, {"same", "opposite"})
    assert (r["tp"], r["fp"], r["fn"]) == (1, 2, 1)


def test_settlement_consistency():
    assert llm_match.settlement_consistent("same", True) == 1.0
    assert llm_match.settlement_consistent("same", False) == 0.0
    assert llm_match.settlement_consistent("opposite", False) == 1.0
    assert np.isnan(llm_match.settlement_consistent("different", True))


class FakeClient:
    """Stands in for anthropic.Anthropic(); records calls, returns a fixed judgment."""

    def __init__(self, relation="equivalent"):
        self.calls = []
        outer = self

        class Messages:
            def create(self, **kw):
                outer.calls.append(kw)
                text = json.dumps({"relation": relation, "same_underlying": True,
                                   "material_differences": [], "confidence": 0.9})
                return SimpleNamespace(stop_reason="end_turn", model=kw["model"],
                                       content=[SimpleNamespace(type="text", text=text)],
                                       usage=SimpleNamespace(input_tokens=10, output_tokens=5))

        self.beta = SimpleNamespace(messages=Messages())


def test_judge_calls_once_then_reads_cache(tmp_path):
    m = _markets()
    c = llm_match.candidates(m, k=5)
    fake = FakeClient("complement")
    cache = tmp_path / "cache.jsonl"
    j = llm_match.judge(m, c, cache, model="test-model", workers=1, client=fake)
    assert len(fake.calls) == len(c) == len(j)
    assert set(j.llm_label) == {"opposite"}
    call = fake.calls[0]
    assert call["output_config"]["format"]["type"] == "json_schema"
    assert "Rules:" in call["messages"][0]["content"]
    again = llm_match.judge(m, c, cache, model="test-model", client=FakeClient())
    assert len(again) == len(c) and set(again.llm_label) == {"opposite"}   # from cache


def test_judge_dry_run_makes_no_calls(tmp_path):
    m = _markets()
    fake = FakeClient()
    j = llm_match.judge(m, llm_match.candidates(m), tmp_path / "c.jsonl", dry_run=True,
                        client=fake)
    assert fake.calls == [] and j.empty


def test_research_runs_on_bundled_sample(tmp_path):
    from pmarb import research
    research.run(ROOT / "data" / "sample" / "live", tmp_path, "TEST")
    text = (tmp_path / "RESULTS.md").read_text()
    for h in ("## Study 1", "## Study 2", "## Study 3", "## Study 4"):
        assert h in text
    assert (tmp_path / "tables" / "study1_pairs.csv").exists()
