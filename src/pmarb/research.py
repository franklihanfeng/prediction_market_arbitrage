"""Run the four research studies on one data directory and write a report.

    python -m pmarb.cli research --data data/research --out reports/research

Reads markets.csv and quotes.csv(.gz) (required) and, when present, quotes_1m.csv.gz,
fed_futures.csv, effr.csv, fedwatch_manual.csv, wide/markets.csv, llm_cache*.jsonl and
data/labels/hand_labels.csv. Writes RESULTS.md, tables/*.csv and figures/*.png.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import calibration, contracts, discovery, events, fedwatch, limits, llm_match, plots
from .config import DATA_DIR, MATCH
from .matching import match_markets
from .pairs import (build_pair_frames, event_pairs, pair_meta, quotes_by_key, realized_event)
from .schema import finalize_markets, finalize_quotes
from .structures import build_structures

HAND_LABELS = DATA_DIR / "labels" / "hand_labels.csv"
MIN_CLUSTERS_FOR_CI = 5


# --------------------------------------------------------------------------------- io


def load_markets(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, keep_default_na=False, na_values=[""], dtype={"market_id": str})
    df = df.astype(object).where(df.notna(), None)
    m = finalize_markets(df.to_dict("records"))
    m["volume"] = pd.to_numeric(m.volume, errors="coerce")
    return m


def load_quotes(d: Path, stem: str = "quotes") -> pd.DataFrame | None:
    for name in (f"{stem}.csv.gz", f"{stem}.csv"):
        if (d / name).exists():
            return finalize_quotes(pd.read_csv(d / name, dtype={"market_id": str})
                                   .to_dict("records"))
    return None


def md(df: pd.DataFrame, digits: int = 3) -> str:
    if df is None or len(df) == 0:
        return "_none_"
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        cells = []
        for v in r:
            if isinstance(v, (float, np.floating)):
                cells.append("—" if np.isnan(v) else f"{v:,.{digits}f}")
            else:
                cells.append(str(v).replace("|", "/"))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def _fmt(x, d=2):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


# ------------------------------------------------------------------------- study 1


def study1(frames, cal, frames_1m, out: Path, fig: Path, banner) -> list[str]:
    r = discovery.run(frames, cal, "1h", lags=2, horizon=24)
    t = r["table"].copy()
    # A component share outside [0, 1] means both venues "error-correct" in the same
    # direction or neither does: leadership is not identified for that pair.
    t["identified"] = t.cs_k.between(0, 1) & (t[["t_alpha_k", "t_alpha_p"]].abs().max(axis=1) > 2)
    t.to_csv(out / "study1_pairs.csv", index=False)
    ok = t[t.identified]
    med, lo, hi = discovery.bootstrap_median(ok.cs_k)
    imed, ilo, ihi = discovery.bootstrap_median(ok.is_k_mid)
    g_pk = int((t.p_poly_to_kalshi < 0.05).sum()) if "p_poly_to_kalshi" in t else 0
    g_kp = int((t.p_kalshi_to_poly < 0.05).sum()) if "p_kalshi_to_poly" in t else 0
    lines = ["## Study 1: who moves first?", "",
             "For each event both venues price, the two prices are cointegrated with known "
             "vector (1, −1). A VECM on hourly bars gives Kalshi's Gonzalo-Granger component "
             "share (CS) and Hasbrouck information share (IS, reported as the midpoint of its "
             "two Cholesky orderings); 1 means Kalshi leads, 0 means Polymarket leads.", "",
             f"- Pairs: {len(t)}; leadership identified in {len(ok)} (CS in [0, 1] and at least "
             "one error-correction coefficient with |t| > 2).",
             f"- Median Kalshi CS: **{_fmt(med)}** (bootstrap 95% CI {_fmt(lo)} to {_fmt(hi)}); "
             f"median IS midpoint {_fmt(imed)} ({_fmt(ilo)} to {_fmt(ihi)}).",
             f"- Granger tests at 5%: Polymarket → Kalshi significant in {g_pk} pairs, "
             f"Kalshi → Polymarket in {g_kp}.",
             f"- Median gap half-life: {_fmt(t.half_life_bars.replace(np.inf, np.nan).median(), 1)}"
             " hours.", ""]
    show = t[["pid", "n", "cs_k", "is_k_low", "is_k_high", "t_alpha_k", "t_alpha_p",
              "half_life_bars", "identified"]].rename(columns={"n": "bars",
                                                                "half_life_bars": "gap_half_life_h"})
    lines += [md(show.sort_values("pid")), ""]
    if len(t.dropna(subset=["cs_k"])):
        plots.shares_chart(t, fig / "study1_shares.png", banner)
        lines += ["![Price-discovery shares](figures/study1_shares.png)", ""]

    def event_block(res, unit, label, fname):
        ev, ab, fth = res["events"], res["absorption"], res["first_to_half"]
        if ev is None or ev.empty:
            return [f"Event study ({label}): no pair was quoted on both venues across a CPI "
                    "release or FOMC decision with a move of at least 2¢.", ""]
        ab.to_csv(out / f"{fname}.csv", index=False)
        n_ev = ev.groupby(["pid", "event_ts"]).ngroups
        f = fth.dropna(subset=["bars_kalshi", "bars_poly"])
        pf = int((f.bars_poly < f.bars_kalshi).sum())
        kf = int((f.bars_kalshi < f.bars_poly).sum())
        tie = int((f.bars_kalshi == f.bars_poly).sum())
        keep = [h for h in (0, 1, 2, 5, 10, 30, 60, 120, 24) if h in set(ab.h)]
        sub = ab[ab.h.isin(keep)].rename(columns={"h": unit, "share_k": "Kalshi share",
                                                 "share_p": "Polymarket share",
                                                 "abs_gap_c": "mean |gap| ¢"})
        plots.absorption_chart(ab, fig / f"{fname}.png", unit, banner)
        return [f"Event study ({label}): {n_ev} pair-events across "
                f"{ev.event_ts.nunique()} releases. First to price half the final move: "
                f"Polymarket in {pf}, Kalshi in {kf}, same bar in {tie}.", "",
                md(sub), "", f"![Absorption]({'figures/' + fname}.png)", ""]

    lines += event_block(r, "hours", "hourly bars", "study1_absorption_1h")
    if frames_1m:
        r1 = {"events": discovery.event_windows(frames_1m, cal, "1min", horizon=120, pre=10)}
        r1["absorption"] = discovery.absorption(r1["events"])
        r1["first_to_half"] = (discovery.first_to_half(r1["events"]) if len(r1["events"])
                               else pd.DataFrame())
        lines += event_block(r1, "minutes", "one-minute bars", "study1_absorption_1m")
    return lines


# ------------------------------------------------------------------------- study 2


def study2(frames, meta, cal, out: Path, fig: Path, banner) -> tuple[list[str], dict]:
    p = limits.panel(frames, meta, cal)
    if p.empty:
        return ["## Study 2: why do gaps persist?", "", "_No paired data._", ""], {}
    bs = limits.band_summary(p)
    bs.to_csv(out / "study2_band.csv", index=False)
    lines = ["## Study 2: why do gaps persist?", "",
             "The cost band is what it costs to trade the gap: Kalshi's half-spread, an "
             "assumed 1¢ Polymarket half-spread and Kalshi's taker fee 0.07·P(1−P). Gaps "
             "inside the band are not worth trading, so theory says they should linger; gaps "
             "outside should be traded away quickly.", "", md(bs, 2), ""]
    try:
        reg = limits.gap_regression(p)
        reg.reset_index(names="variable").to_csv(out / "study2_regression.csv", index=False)
        lines += [f"What predicts the size of the gap: OLS of |gap| in cents on standardised "
                  f"variables with indicator fixed effects, SEs clustered by pair "
                  f"(n = {reg.attrs['n']:,} pair-hours, {reg.attrs['clusters']} clusters, "
                  f"R² = {reg.attrs['r2']:.2f}). With few clusters the clustered SEs are "
                  "themselves noisy.", "", md(reg.reset_index(names="variable"), 3), ""]
    except Exception as e:
        lines += [f"_Regression skipped: {type(e).__name__}: {e}_", ""]
    th = limits.threshold_ar(p)
    lines += ["Decay inside vs outside the band (threshold AR(1), pair bootstrap):", "",
              f"- Inside: φ = {_fmt(th['phi_inside'], 3)} (95% CI {_fmt(th['phi_inside_ci'][0], 3)}"
              f" to {_fmt(th['phi_inside_ci'][1], 3)}), half-life "
              f"**{_fmt(th['half_life_inside_bars'], 1)} h** over {th['n_inside']:,} pair-hours.",
              f"- Outside: φ = {_fmt(th['phi_outside'], 3)} (95% CI "
              f"{_fmt(th['phi_outside_ci'][0], 3)} to {_fmt(th['phi_outside_ci'][1], 3)}), "
              f"half-life **{_fmt(th['half_life_outside_bars'], 1)} h** over "
              f"{th['n_outside']:,} pair-hours.",
              f"- Share of bootstrap draws where outside gaps are NOT faster: "
              f"{_fmt(th['p_outside_not_faster'], 3)}.", ""]
    dc = limits.decay_curves(p)
    dc.to_csv(out / "study2_decay.csv", index=False)
    plots.decay_chart(dc, fig / "study2_decay.png", banner)
    lines += ["![Gap decay](figures/study2_decay.png)", ""]
    oos = limits.predict_oos(p)
    if oos:
        lines += [f"Out-of-sample prediction of 'a tradable gap is open next hour' (logit "
                  f"trained before {oos.get('cutoff')}, tested after; test base rate "
                  f"{_fmt(oos.get('base_rate_test'), 3)}):", ""]
        for k in ("persistence_only", "features_only", "features_plus_persistence"):
            v = oos.get(f"auc_{k}")
            if v is not None:
                lines.append(f"- AUC, {k.replace('_', ' ')}: "
                             f"{v if isinstance(v, str) else f'{v:.3f}'}")
        lines.append("")
    return lines, {"threshold": th, "oos": oos}


# ------------------------------------------------------------------------- study 3


def fedwatch_benchmark(markets, quotes, futures, effr, manual) -> pd.DataFrame:
    """Venue probability vs futures-implied probability for each Fed decision contract,
    at 3 pm ET on each trading day before the meeting."""
    meetings = [events._et(d, "14:00") for d in events.FOMC_DECISION_DAYS]
    naive = [m.tz_convert(events.ET).tz_localize(None).normalize() for m in meetings]
    parts = []
    if futures is not None and len(futures):
        e = None
        if effr is not None and len(effr):
            e = effr.assign(date=pd.to_datetime(effr.date)).set_index("date").effr
        mp = fedwatch.meeting_probs(futures, naive, e)
        if len(mp):
            parts.append(mp.assign(source="futures"))
    if manual is not None and len(manual):
        mm = manual.assign(meeting=pd.to_datetime(manual.meeting), date=pd.to_datetime(manual.date))
        parts.append(mm.assign(source="manual")[["meeting", "date", "step", "prob", "source"]])
    if not parts:
        return pd.DataFrame()
    mp = pd.concat(parts, ignore_index=True)
    res = markets.set_index(["venue", "market_id"]).result.to_dict()
    qk = quotes_by_key(quotes)
    rows = []
    for c in contracts.parse_markets(markets):
        if c.family.indicator != "fed_decision" or (c.venue, c.market_id) not in qk:
            continue
        mt = [m for m in naive if m.strftime("%Y-%m") == c.family.period]
        r = res.get((c.venue, c.market_id))
        if not mt or r not in ("yes", "no"):
            continue
        sub = mp[mp.meeting == mt[0]]
        if sub.empty:
            continue
        s = calibration.market_prob_series(qk[(c.venue, c.market_id)], c.venue)
        for (date, source), g in sub.groupby(["date", "source"]):
            pf = float(g[(g.step >= c.lo) & (g.step <= c.hi)].prob.sum())
            t = pd.Timestamp(date).tz_localize(events.ET) + pd.Timedelta(hours=15)
            pv = calibration.prob_at(s, t.tz_convert("UTC"), "6h")
            if np.isnan(pv):
                continue
            rows.append({"venue": c.venue, "market_id": c.market_id, "meeting": mt[0],
                         "date": date, "source": source,
                         "days_before": (mt[0] - pd.Timestamp(date)).days,
                         "p_venue": pv, "p_fedwatch": pf, "y": 1.0 if r == "yes" else 0.0})
    return pd.DataFrame(rows)


def study3(markets, quotes, frames, out: Path, fig: Path, banner, data: Path) -> list[str]:
    cs = contracts.parse_markets(markets)
    cluster = {(c.venue, c.market_id): f"{c.family.indicator}:{c.family.period}" for c in cs}
    f = calibration.forecasts(markets, quotes, cluster)
    lines = ["## Study 3: whose prices are better forecasts?", ""]
    if f.empty:
        return lines + ["_No settled markets with prices._", ""]
    vs = calibration.venue_scores(f)
    vs.loc[vs.clusters < MIN_CLUSTERS_FOR_CI, "brier_ci"] = f"n/a (<{MIN_CLUSTERS_FOR_CI} releases)"
    vs.to_csv(out / "study3_venue_scores.csv", index=False)
    lines += ["Every settled market scored on its own venue (different question sets, so this "
              "is each venue's calibration, not a contest). Brier CIs resample whole release "
              "families.", "",
              md(vs[["venue", "hours_before_close", "markets", "clusters", "brier", "brier_ci",
                     "log_loss", "ece", "reliability", "resolution"]], 3), ""]
    f24 = f[f.h == 24]
    curves = {v: calibration.calibration_curve(g.p, g.y, bins=5) for v, g in f24.groupby("venue")
              if len(g) >= 10}
    if curves:
        plots.calibration_chart(curves, fig / "study3_calibration.png", banner)
        lines += ["![Calibration](figures/study3_calibration.png)", ""]
    pairs = event_pairs(build_structures(cs))
    res = markets.set_index(["venue", "market_id"]).result.to_dict()
    outcomes = {p.pid: realized_event(p, res) for p in pairs}
    meta = pair_meta(pairs, markets)
    close = dict(zip(meta.pid, meta.close_time))
    fam = dict(zip(meta.pid, meta.family))
    d, summ = calibration.head_to_head(frames, outcomes, close, fam)
    if len(summ):
        summ = summ.copy()
        summ.loc[summ.clusters < MIN_CLUSTERS_FOR_CI, "diff_ci"] = (
            f"n/a (<{MIN_CLUSTERS_FOR_CI} releases)")
        summ.to_csv(out / "study3_head_to_head.csv", index=False)
        lines += ["Head to head on the same event at the same moment (negative difference = "
                  "Kalshi more accurate):", "", md(summ, 4), ""]
    fut = pd.read_csv(data / "fed_futures.csv") if (data / "fed_futures.csv").exists() else None
    effr = pd.read_csv(data / "effr.csv") if (data / "effr.csv").exists() else None
    man = (pd.read_csv(data / "fedwatch_manual.csv")
           if (data / "fedwatch_manual.csv").exists() else None)
    fw = fedwatch_benchmark(markets, quotes, fut, effr, man)
    if len(fw):
        fw.to_csv(out / "study3_fedwatch.csv", index=False)
        rows = []
        for (venue, src), g in fw.groupby(["venue", "source"]):
            for lab, sel in (("all days", g), ("last 7 days", g[g.days_before <= 7])):
                if len(sel):
                    rows.append({"venue": venue, "benchmark": src, "window": lab,
                                 "obs": len(sel), "meetings": sel.meeting.nunique(),
                                 "mean_abs_diff_c": 100 * (sel.p_venue - sel.p_fedwatch).abs().mean(),
                                 "brier_venue": calibration.brier(sel.p_venue, sel.y),
                                 "brier_fedwatch": calibration.brier(sel.p_fedwatch, sel.y)})
        lines += ["Fed decision markets vs the fed funds futures benchmark (CME FedWatch "
                  "method), compared at 3 pm ET on each trading day before the meeting:", "",
                  md(pd.DataFrame(rows), 3), ""]
    else:
        lines += ["FedWatch benchmark: not run (no fed_futures.csv or fedwatch_manual.csv in "
                  "the data folder).", ""]
    return lines


# ------------------------------------------------------------------------- study 4


def _llm_caches(data: Path, name: str) -> Path:
    return data / name


def _judged_by_model(markets, cands, cache: Path) -> dict[str, pd.DataFrame]:
    if not cache.exists():
        return {}
    models = sorted({r.get("model") for r in llm_match.load_cache(cache).values()} - {None})
    return {m: llm_match.judge(markets, cands, cache, model=m, dry_run=True) for m in models}


def study4(markets, data: Path, out: Path) -> list[str]:
    lines = ["## Study 4: can an LLM tell when two contracts are the same bet?", ""]
    cands = llm_match.candidates(markets)
    g = llm_match.gold(markets, cands, HAND_LABELS)
    g["settlement_consistent"] = [llm_match.settlement_consistent(a, b)
                                  for a, b in zip(g.label, g.settled_same)]
    rec = llm_match.candidate_recall(markets, cands)
    k = markets[markets.venue == "kalshi"]
    p = markets[markets.venue == "polymarket"]
    tm = match_markets(k, p, MATCH)
    judged = _judged_by_model(markets, cands, _llm_caches(data, "llm_cache.jsonl"))
    table, conf = llm_match.evaluate(cands, g, tm, None)
    for model, j in judged.items():
        t2, c2 = llm_match.evaluate(cands, g, tm, j)
        row = t2[t2.method == "LLM judge"].assign(method=f"LLM judge ({model}, "
                                                         f"{len(j)} judged)")
        table = pd.concat([table, row], ignore_index=True)
        conf = c2
    table.to_csv(out / "study4_eval.csv", index=False)
    lab = g.label.value_counts().to_dict()
    cons = g.dropna(subset=["settlement_consistent"])
    lines += [f"Candidates: each Kalshi market's 10 most similar Polymarket questions closing "
              f"within a week: {len(cands):,} pairs. They contain {rec['surfaced_by_candidates']}"
              f" of the {rec['tradable_pairs_in_universe']} exactly tradable pairs in the data.",
              "",
              f"Labelled candidates: {len(g)} ({lab.get('same', 0)} same, "
              f"{lab.get('opposite', 0)} opposite, {lab.get('different', 0)} different), from the "
              "contract-terms parser plus any hand labels. Settlement check: "
              f"{int(cons.settlement_consistent.sum())} of {len(cons)} same/opposite labels "
              "agree with how both markets actually settled.", "",
              md(table[["method", "labelled_pairs", "tradable_precision", "tradable_recall",
                        "tradable_f1", "accuracy_3class"]], 3), ""]
    if not judged:
        lines += ["The LLM judge has not been run on this data yet (it needs an Anthropic API "
                  "key): `python -m pmarb.cli llm-judge --data <folder>`.", ""]
    elif len(conf):
        lines += ["Confusion matrix, gold label × LLM label:", "",
                  md(conf.reset_index()), ""]
    wide = data / "wide" / "markets.csv"
    if wide.exists():
        wm = load_markets(wide)
        wc = llm_match.candidates(wm)
        wj = _judged_by_model(wm, wc, data / "wide" / "llm_cache.jsonl")
        lines += [f"Wide universe (any topic): {len(wm):,} markets, {len(wc):,} candidates."]
        for model, j in wj.items():
            trad = j[j.llm_label.isin(["same", "opposite"])]
            st = llm_match.settlement(wm, trad).merge(trad, on=["kalshi_id", "poly_id"])
            st["ok"] = [llm_match.settlement_consistent(a, b)
                        for a, b in zip(st.llm_label, st.settled_same)]
            st.to_csv(out / f"study4_wide_{model}.csv", index=False)
            known = st.dropna(subset=["ok"])
            lines.append(f"- {model}: judged {len(j):,}, called {len(trad)} tradable; of the "
                         f"{len(known)} where both settled, {int((known.ok == 0).sum())} settled "
                         "in a way that contradicts the call (a lower bound on errors: a wrong "
                         "match can still settle the same way by luck).")
        wk = wm[wm.venue == "kalshi"]
        wp = wm[wm.venue == "polymarket"]
        wt = match_markets(wk, wp, MATCH)
        if len(wt):
            st = llm_match.settlement(wm, wt)
            known = st.dropna(subset=["settled_same"])
            lines.append(f"- Text matcher: {len(wt)} pairs; of the {len(known)} where both "
                         f"settled, {int((known.settled_same == False).sum())} settled "  # noqa: E712
                         "differently.")
        lines.append("")
    return lines


# --------------------------------------------------------------------------- driver


def run(data: Path, out: Path, banner: str | None = None) -> dict:
    markets = load_markets(data / "markets.csv")
    quotes = load_quotes(data)
    if quotes is None:
        raise SystemExit(f"no quotes.csv(.gz) in {data}")
    out.mkdir(parents=True, exist_ok=True)
    fig = out / "figures"
    fig.mkdir(exist_ok=True)
    tab = out / "tables"
    tab.mkdir(exist_ok=True)
    cal = events.calendar(markets)
    pairs = event_pairs(build_structures(contracts.parse_markets(markets)))
    qk = quotes_by_key(quotes)
    frames = build_pair_frames(pairs, markets, qk)
    q1 = load_quotes(data, "quotes_1m")
    frames_1m = build_pair_frames(pairs, markets, quotes_by_key(q1), "1min", "15min") if (
        q1 is not None and len(q1)) else {}
    meta = pair_meta(pairs, markets)
    nk = int((markets.venue == "kalshi").sum())
    npm = int((markets.venue == "polymarket").sum())
    lines = [f"# Research results{' (' + banner + ')' if banner else ''}", ""]
    if banner:
        lines += [f"> **{banner}.** Small sample: read the numbers as a demonstration of the "
                  "method, not as findings. Run `fetch-research` for the full 2025–2026 data.",
                  ""]
    lines += [f"Data: {nk:,} Kalshi and {npm:,} Polymarket markets closing "
              f"{markets.close_time.min():%Y-%m-%d} to {markets.close_time.max():%Y-%m-%d}; "
              f"{len(frames)} same-event pairs with prices on both venues; "
              f"{len(cal)} CPI releases and FOMC decisions in the calendar.", ""]
    lines += study1(frames, cal, frames_1m, tab, fig, banner)
    s2, extra = study2(frames, meta, cal, tab, fig, banner)
    lines += s2
    lines += study3(markets, quotes, frames, tab, fig, banner, data)
    lines += study4(markets, data, tab)
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n")
    (tab / "summary.json").write_text(json.dumps(extra, indent=2, default=str))
    print(f"Wrote {out / 'RESULTS.md'}")
    return extra
