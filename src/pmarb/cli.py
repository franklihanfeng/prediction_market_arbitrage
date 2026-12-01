"""Command line entry point.

    python -m pmarb.cli fetch --start 2026-01-01   # live public APIs, no keys
    python -m pmarb.cli report                     # analyse data/processed -> reports/live
    python -m pmarb.cli report --data data/sample/live --out reports/live
    python -m pmarb.cli demo                       # offline, SYNTHETIC data, pipeline check

Research studies (see README):
    python -m pmarb.cli fetch-research --start 2025-01-01 [--wide]
    python -m pmarb.cli research --data data/research
    python -m pmarb.cli llm-judge --data data/research [--wide] [--limit 50]
    python -m pmarb.cli label --data data/research     # hand-label pairs for Study 4
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from . import backtest, contracts, kalshi, matching, plots, polymarket, synthetic
from .config import BACKTEST, DATA_DIR, FEES, MATCH, PROCESSED_DIR, RAW_DIR, REPORTS_DIR
from .http import CachedClient
from .schema import finalize_markets, finalize_quotes
from .structures import Structure, build_structures, pairs_from_matches

MANUAL = DATA_DIR / "matches_manual.csv"


def _save(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _load_markets(d: Path) -> pd.DataFrame:
    df = pd.read_csv(d / "markets.csv", keep_default_na=False, na_values=[""])
    df = df.astype(object).where(df.notna(), None)
    return finalize_markets(df.to_dict("records"))


def _load_quotes(d: Path) -> pd.DataFrame:
    for name in ("quotes.csv.gz", "quotes.csv"):
        if (d / name).exists():
            return finalize_quotes(pd.read_csv(d / name).to_dict("records"))
    raise FileNotFoundError(f"no quotes.csv(.gz) in {d}")


def apply_manual(matches: pd.DataFrame, markets: pd.DataFrame) -> pd.DataFrame:
    """data/matches_manual.csv: kalshi_id,poly_id,action  (action = add | drop)."""
    if not MANUAL.exists():
        return matches
    man = pd.read_csv(MANUAL)
    drop = man[man.action == "drop"]
    keep = ~matches.set_index(["kalshi_id", "poly_id"]).index.isin(
        list(zip(drop.kalshi_id, drop.poly_id)))
    matches = matches[keep]
    q = markets.set_index(["venue", "market_id"]).question
    adds = [{"kalshi_id": r.kalshi_id, "poly_id": r.poly_id,
             "kalshi_question": q.get(("kalshi", r.kalshi_id), ""),
             "poly_question": q.get(("polymarket", r.poly_id), ""),
             "text_score": None, "close_gap_days": None, "flags": "manual"}
            for r in man[man.action == "add"].itertuples()]
    return pd.concat([matches, pd.DataFrame(adds)], ignore_index=True) if adds else matches


def text_matches(markets: pd.DataFrame) -> pd.DataFrame:
    k = markets[markets.venue == "kalshi"]
    p = markets[markets.venue == "polymarket"]
    return apply_manual(matching.match_markets(k, p, MATCH), markets)


def strict_structures(markets: pd.DataFrame) -> list[Structure]:
    return build_structures(contracts.parse_markets(markets))


def structures_table(structs: list[Structure], markets: pd.DataFrame) -> pd.DataFrame:
    q = markets.set_index(["venue", "market_id"]).question.to_dict()
    rows = []
    for s in structs:
        legs = [f"{leg.side.upper()} {leg.venue} {leg.market_id}" for leg in s.legs]
        rows.append({"sid": s.sid, "kind": s.kind, "family": s.family, "payout": s.payout,
                     "legs": " + ".join(legs),
                     "questions": " | ".join(str(q.get((leg.venue, leg.market_id), ""))
                                             for leg in s.legs),
                     "notes": "; ".join(n for n in s.notes if n)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------- fetch

def cmd_fetch(args):
    client = CachedClient(RAW_DIR)
    end = args.end or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    print(f"Kalshi: series {MATCH.kalshi_series}")
    km = kalshi.fetch_markets(client, MATCH.kalshi_series, status=args.kalshi_status)
    km = km[(km.close_time >= args.start) & (km.close_time <= end)]
    print(f"  {len(km)} markets")
    print(f"Polymarket: keyword filter {MATCH.poly_keywords}")
    pm = polymarket.fetch_markets(client, MATCH.poly_keywords, args.start, end)
    print(f"  {len(pm)} binary markets")
    markets = pd.concat([km, pm], ignore_index=True)
    matches = text_matches(markets)
    strict = strict_structures(markets)
    print(f"Text matching: {len(matches)} pairs. Contract-terms matching: {len(strict)} "
          "locked-in structures.")
    needed = {(leg.venue, leg.market_id) for s in strict for leg in s.legs}
    needed |= {("kalshi", m.kalshi_id) for m in matches.itertuples()}
    needed |= {("polymarket", m.poly_id) for m in matches.itertuples()}
    meta = markets.set_index(["venue", "market_id"])
    print(f"Fetching hourly price history for {len(needed)} markets")
    frames = []
    for i, key in enumerate(sorted(needed), 1):
        m = meta.loc[key]
        if pd.isna(m.close_time):
            continue
        t1 = int(m.close_time.timestamp())
        t0 = int((m.close_time - timedelta(days=args.lookback_days)).timestamp())
        if key[0] == "kalshi":
            frames.append(kalshi.fetch_candles(client, m.series, key[1], t0, t1, "1h"))
        else:
            frames.append(polymarket.fetch_history(client, key[1], m.yes_token, t0, t1, 60))
        if i % 25 == 0 or i == len(needed):
            print(f"  {i}/{len(needed)}")
    quotes = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    _save(markets, PROCESSED_DIR / "markets.csv")
    _save(matches, PROCESSED_DIR / "matches.csv")
    _save(quotes, PROCESSED_DIR / "quotes.csv.gz")
    print(f"Saved to {PROCESSED_DIR}")


# ---------------------------------------------------------------------------- analysis

SENSITIVITY = [(sm, hs, lag) for sm in (1, 3) for hs in (0.005, 0.01, 0.02) for lag in (0, 1)]


def analyse(data: Path, out: Path, banner: str | None = None, strict_mode: bool = True):
    markets, quotes = _load_markets(data), _load_quotes(data)
    results = markets.set_index(["venue", "market_id"]).result.to_dict()
    if (data / "matches.csv").exists():
        matches = pd.read_csv(data / "matches.csv", keep_default_na=False)
    else:
        matches = text_matches(markets)
    naive = pairs_from_matches(matches)
    strict = strict_structures(markets) if strict_mode else []
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    for name, structs in (("strict", strict), ("naive", naive)):
        if not structs:
            continue
        sp, ep = backtest.run(structs, markets, quotes, BACKTEST, FEES)
        summ = backtest.summarize(sp, ep, structs, results, BACKTEST)
        res[name] = {"structures": structs, "spreads": sp, "episodes": ep, "summary": summ}
        _save(structures_table(structs, markets), out / f"{name}_structures.csv")
        _save(ep, out / f"{name}_episodes.csv")
    if not res:
        raise SystemExit("No structures or pairs found in this data.")
    main = "strict" if "strict" in res else "naive"
    sens = []
    for sm, hs, lag in SENSITIVITY:
        cfg = replace(BACKTEST, poly_smoothing_bars=sm, poly_half_spread=hs,
                      execution_lag_bars=lag)
        sp, ep = backtest.run(res[main]["structures"], markets, quotes, cfg, FEES)
        s = backtest.summarize(sp, ep, res[main]["structures"], results, cfg)
        sens.append({"smoothing_bars": sm, "poly_half_spread_cents": hs * 100,
                     "lag_bars": lag, "share_hours_net_gap": s.get("share_hours_net_gap"),
                     "episodes": s.get("episodes", 0),
                     "realized_pnl_usd": s.get("realized_pnl_usd", 0.0)})
    sens = pd.DataFrame(sens)
    _save(sens, out / "sensitivity.csv")
    summary = {k: v["summary"] for k, v in res.items()}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    write_report(out, markets, matches, res, main, sens, banner)
    return summary


def _md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        cells = []
        for v in r:
            if isinstance(v, float):
                cells.append(f"{v:,.2f}")
            else:
                cells.append(str(v).replace("|", "/"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


LABELS = {"strict": "Contract-terms matching", "naive": "Text matching (naive)"}


def _summary_table(res: dict) -> str:
    keys: list[str] = []
    for v in res.values():
        keys += [k for k in v["summary"] if k not in keys]
    names = list(res)
    lines = ["| Metric | " + " | ".join(LABELS[n] for n in names) + " |",
             "|---|" + "---|" * len(names)]
    for k in keys:
        lines.append(f"| {k} | " + " | ".join(str(res[n]["summary"].get(k, "—"))
                                               for n in names) + " |")
    return "\n".join(lines)


def write_report(out: Path, markets, matches, res, main, sens, banner):
    fig = out / "figures"
    fig.mkdir(parents=True, exist_ok=True)
    nk = int((markets.venue == "kalshi").sum())
    npm = int((markets.venue == "polymarket").sum())
    lines = [f"# Results{' (' + banner + ')' if banner else ''}", ""]
    if banner:
        lines += [f"> **{banner}.** These numbers come from generated data and only show "
                  "that the pipeline runs end to end. They are not findings about real markets.",
                  ""]
    lines += [f"Data: {nk} Kalshi markets and {npm} Polymarket binary markets, closing "
              f"{markets.close_time.min():%Y-%m-%d} to {markets.close_time.max():%Y-%m-%d}.", "",
              "Assumptions: Kalshi taker fee "
              f"{FEES.kalshi_taker_rate:.2f}·C·P·(1−P) rounded up to the cent; Polymarket fee "
              f"rate {FEES.poly_taker_rate}; Polymarket price ± {BACKTEST.poly_half_spread*100:g}¢ "
              f"half-spread, {BACKTEST.poly_smoothing_bars}-bar trailing median; "
              f"{BACKTEST.contracts} contracts per trade; entry {BACKTEST.execution_lag_bars} "
              f"bar ({BACKTEST.bar}) after the gap is first seen; P&L from each venue's actual "
              "settlement.", "", "## Summary", "", _summary_table(res), ""]
    m = res[main]
    sp, ep = m["spreads"], m["episodes"]
    if len(ep):
        fam = (ep.assign(fam=ep.family.str.split(":").str[0])
               .groupby("fam").agg(episodes=("sid", "size"),
                                   realized_pnl_usd=("realized_pnl", "sum"))
               .reset_index().rename(columns={"fam": "family"}))
        top = (ep.assign(realized_pnl=pd.to_numeric(ep.realized_pnl))
               .sort_values("realized_pnl", ascending=False).head(5)
               [["sid", "entry_ts", "max_edge", "entry_edge", "realized_pnl"]])
        top = top.assign(entry_ts=top.entry_ts.astype(str).str[:16],
                         max_edge=(top.max_edge * 100).round(2),
                         entry_edge=(top.entry_edge * 100).round(2))
        top.columns = ["structure", "entry (UTC)", "peak edge ¢", "edge at entry ¢",
                       "realized P&L $"]
        lines += [f"## By family ({LABELS[main].lower()})", "", _md(fam), "",
                  "## Largest five episodes", "", _md(top), ""]
    lines += ["## Sensitivity", "",
              f"Realized P&L ({LABELS[main].lower()}) as the execution assumptions change.", "",
              _md(sens), ""]
    if len(sp):
        plots.edge_histogram(sp, fig / "edge_histogram.png", banner)
        plots.episode_durations(ep, fig / "episode_durations.png", banner)
        plots.sensitivity_chart(sens, fig / "sensitivity.png", banner)
        best = sp.groupby("sid").net_edge.apply(lambda x: int((x > 0).sum())).idxmax()
        s = next(x for x in m["structures"] if x.sid == best)
        plots.structure_chart(s, sp[sp.sid == best], fig / "example_structure.png", banner)
        lines += ["## Charts", "", "![Edge histogram](figures/edge_histogram.png)", "",
                  "![Example structure](figures/example_structure.png)", "",
                  "![Episode durations](figures/episode_durations.png)", "",
                  "![Sensitivity](figures/sensitivity.png)", ""]
    if "naive" in res and len(res["naive"]["episodes"]):
        bad = res["naive"]["episodes"]
        bad = bad[bad.resolved_as_planned == False]  # noqa: E712
        if len(bad):
            ids = bad.family.str.replace("text:", "", regex=False).unique()
            mm = matches[matches.kalshi_id.isin(ids)][["kalshi_question", "poly_question"]]
            lines += ["## Text matches that settled differently", "",
                      "Pairs the naive matcher treated as the same bet, where the two legs "
                      "did not pay $1 together.", "", _md(mm.drop_duplicates().head(15)), ""]
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote {out / 'RESULTS.md'}")


def cmd_report(args):
    summary = analyse(args.data, args.out)
    print(json.dumps(summary, indent=2, default=str))


def cmd_match(args):
    markets = _load_markets(args.data)
    matches = text_matches(markets)
    _save(matches, args.data / "matches.csv")
    strict = strict_structures(markets)
    print(f"{len(matches)} text pairs, {len(strict)} contract-terms structures")
    if strict:
        print(structures_table(strict, markets)[["sid", "legs"]].to_string(index=False))


def cmd_demo(args):
    d = DATA_DIR / "sample" / "synthetic"
    if args.regenerate or not (d / "quotes.csv.gz").exists():
        markets, quotes = synthetic.generate()
        _save(markets, d / "markets.csv")
        _save(quotes, d / "quotes.csv.gz")
    markets = _load_markets(d)
    _save(text_matches(markets), d / "matches.csv")
    summary = analyse(d, REPORTS_DIR / "demo", "SYNTHETIC DEMO DATA", strict_mode=False)
    print(json.dumps(summary, indent=2, default=str))


# ---------------------------------------------------------------------------- research

def cmd_fetch_research(args):
    from . import research_fetch
    research_fetch.run(args.start, args.end, args.lookback_days, not args.no_minutes,
                       args.wide, args.wide_start, args.wide_max)


def cmd_research(args):
    from . import research
    research.run(args.data, args.out, args.banner)


def cmd_llm_judge(args):
    from . import llm_match, research
    d = args.data / "wide" if args.wide else args.data
    markets = research.load_markets(d / "markets.csv")
    cands = llm_match.candidates(markets)
    if args.labelled_only:
        g = llm_match.gold(markets, cands, research.HAND_LABELS)
        cands = cands.merge(g[["kalshi_id", "poly_id"]], on=["kalshi_id", "poly_id"])
    j = llm_match.judge(markets, cands, d / "llm_cache.jsonl", model=args.model,
                        workers=args.workers, limit=args.limit, dry_run=args.dry_run)
    print(f"{len(j)} candidates have a judgment from {args.model}. "
          f"Re-run `research --data {args.data}` to score them.")


def cmd_label(args):
    """Interactive: show candidate pairs the parser cannot label, record same/opposite/different."""
    from . import llm_match, research
    d = args.data / "wide" if args.wide else args.data
    markets = research.load_markets(d / "markets.csv")
    cands = llm_match.candidates(markets)
    done = llm_match.load_hand_labels(research.HAND_LABELS)
    parsed = llm_match.parser_labels(markets, cands)
    skip = set(zip(done.kalshi_id, done.poly_id)) | set(zip(parsed.kalshi_id, parsed.poly_id))
    todo = cands[[(k, p) not in skip for k, p in zip(cands.kalshi_id, cands.poly_id)]]
    todo = todo.sort_values("text_score", ascending=False).head(args.n)
    mk = markets.set_index(["venue", "market_id"])
    research.HAND_LABELS.parent.mkdir(parents=True, exist_ok=True)
    new = not research.HAND_LABELS.exists()
    keys = {"s": "same", "o": "opposite", "d": "different"}
    with research.HAND_LABELS.open("a") as f:
        if new:
            f.write("kalshi_id,poly_id,label\n")
        for i, r in enumerate(todo.itertuples(), 1):
            k, p = mk.loc[("kalshi", r.kalshi_id)], mk.loc[("polymarket", r.poly_id)]
            print(f"\n[{i}/{len(todo)}] text score {r.text_score}")
            print(f"A (Kalshi)     {k.question}\n  {str(k.rules)[:600]}")
            print(f"B (Polymarket) {p.question}\n  {str(p.rules)[:600]}")
            a = input("same / opposite / different / skip / quit [s/o/d/k/q]: ").strip().lower()
            if a == "q":
                break
            if a in keys:
                f.write(f"{r.kalshi_id},{r.poly_id},{keys[a]}\n")
                f.flush()
    print(f"Saved to {research.HAND_LABELS}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pmarb")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="pull markets + price history from the public APIs")
    f.add_argument("--start", default="2025-01-01")
    f.add_argument("--end", default=None)
    f.add_argument("--lookback-days", type=int, default=60)
    f.add_argument("--kalshi-status", default="settled")
    f.set_defaults(fn=cmd_fetch)
    for name, fn in (("match", cmd_match), ("report", cmd_report), ("backtest", cmd_report)):
        s = sub.add_parser(name)
        s.add_argument("--data", type=Path, default=PROCESSED_DIR)
        s.add_argument("--out", type=Path, default=REPORTS_DIR / "live")
        s.set_defaults(fn=fn)
    d = sub.add_parser("demo", help="run everything offline on the synthetic sample")
    d.add_argument("--regenerate", action="store_true")
    d.set_defaults(fn=cmd_demo)

    fr = sub.add_parser("fetch-research", help="wider data pull for the research studies")
    fr.add_argument("--start", default="2025-01-01")
    fr.add_argument("--end", default=None)
    fr.add_argument("--lookback-days", type=int, default=30)
    fr.add_argument("--no-minutes", action="store_true", help="skip one-minute event data")
    fr.add_argument("--wide", action="store_true", help="also pull all topics (Study 4)")
    fr.add_argument("--wide-start", default=None, help="default: 90 days before --end")
    fr.add_argument("--wide-max", type=int, default=20000)
    fr.set_defaults(fn=cmd_fetch_research)
    r = sub.add_parser("research", help="run the four studies and write RESULTS.md")
    r.add_argument("--data", type=Path, default=DATA_DIR / "research")
    r.add_argument("--out", type=Path, default=REPORTS_DIR / "research")
    r.add_argument("--banner", default=None)
    r.set_defaults(fn=cmd_research)
    from .llm_match import DEFAULT_MODEL
    j = sub.add_parser("llm-judge", help="Study 4: ask an LLM (your ANTHROPIC_API_KEY)")
    j.add_argument("--data", type=Path, default=DATA_DIR / "research")
    j.add_argument("--wide", action="store_true")
    j.add_argument("--model", default=DEFAULT_MODEL)
    j.add_argument("--workers", type=int, default=4)
    j.add_argument("--limit", type=int, default=None, help="judge at most this many new pairs")
    j.add_argument("--labelled-only", action="store_true",
                   help="only pairs with a parser or hand label (cheapest useful run)")
    j.add_argument("--dry-run", action="store_true", help="count and estimate, call nothing")
    j.set_defaults(fn=cmd_llm_judge)
    lb = sub.add_parser("label", help="Study 4: hand-label candidate pairs")
    lb.add_argument("--data", type=Path, default=DATA_DIR / "research")
    lb.add_argument("--wide", action="store_true")
    lb.add_argument("-n", type=int, default=100)
    lb.set_defaults(fn=cmd_label)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
