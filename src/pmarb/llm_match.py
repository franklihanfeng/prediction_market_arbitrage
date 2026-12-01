"""Study 4: can a language model read two markets' rules and tell whether they are the same bet?

The contract-terms parser (contracts.py) is exact but only knows CPI, GDP and Fed wording,
and the text matcher (matching.py) is general but cannot tell "above 3.6%" from "be 3.6%".
An LLM that reads the full resolution rules could be both. This module

1. generates candidate pairs (for each Kalshi market, its top-10 Polymarket markets by
   character TF-IDF similarity, closing within a week of each other),
2. labels candidates where ground truth is known:
     - parser labels: both markets parse into contract terms, so the relation follows from
       the outcome intervals (same / opposite / different), and
     - hand labels from data/labels/hand_labels.csv (written by `pmarb label`), which take
       precedence;
   every label is also checked against how the two markets actually settled,
3. asks an LLM for the relation of each candidate (Anthropic API, your own key; responses
   cached in JSONL so a run is paid for once and the evaluation is reproducible), and
4. scores the LLM against the text matcher on precision and recall, and checks the
   settlement agreement of every pair it calls tradable, including pairs outside CPI/Fed
   where no parser exists.

Labels: same = YES on both pays in exactly the same outcomes; opposite = YES on one pays
exactly when the other pays NO; different = anything else (including one implying the
other, which is not a locked-in trade).
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .contracts import Contract, parse_markets
from .matching import canonical

PROMPT_VERSION = "v1"
# Pass --model to choose. The default is a current mid-size model; change it freely.
DEFAULT_MODEL = os.environ.get("PMARB_LLM_MODEL", "claude-sonnet-5-5")
RULES_CHARS = 3000
LABELS = ("same", "opposite", "different")

# ------------------------------------------------------------------------- candidates


def candidates(markets: pd.DataFrame, k: int = 10, max_gap_days: float = 7.0,
               chunk: int = 500) -> pd.DataFrame:
    """For each Kalshi market, its k most similar Polymarket questions closing nearby."""
    km = markets[markets.venue == "kalshi"].reset_index(drop=True)
    pm = markets[markets.venue == "polymarket"].reset_index(drop=True)
    cols = ["kalshi_id", "poly_id", "text_score", "rank", "gap_days"]
    if km.empty or pm.empty:
        return pd.DataFrame(columns=cols)

    def clean(s):
        return [canonical(x) for x in s.fillna("")]

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    vec.fit(clean(km.question) + clean(pm.question))
    xk, xp = vec.transform(clean(km.question)), vec.transform(clean(pm.question))
    kc = km.close_time.values.astype("datetime64[s]").astype("int64")
    pc = pm.close_time.values.astype("datetime64[s]").astype("int64")
    rows = []
    for a in range(0, len(km), chunk):      # chunked: the wide universe is large
        b = min(a + chunk, len(km))
        sim = cosine_similarity(xk[a:b], xp)
        gap = np.abs(kc[a:b, None] - pc[None, :]) / 86400.0
        sim = np.where(gap <= max_gap_days, sim, -1.0)
        for i in range(b - a):
            order = np.argsort(-sim[i])[:k]
            for r, j in enumerate(order, 1):
                if sim[i, j] <= 0:
                    break
                rows.append({"kalshi_id": km.market_id[a + i], "poly_id": pm.market_id[j],
                             "text_score": round(float(sim[i, j]), 4), "rank": r,
                             "gap_days": round(float(gap[i, j]), 2)})
    return pd.DataFrame(rows, columns=cols)


# ----------------------------------------------------------------------------- labels


def relation(a: Contract, b: Contract) -> str:
    if a.family != b.family:
        return "different"
    if (a.lo, a.hi) == (b.lo, b.hi):
        return "same"
    if a.complement_of(b) or b.complement_of(a):
        return "opposite"
    return "different"


def parser_labels(markets: pd.DataFrame, cands: pd.DataFrame) -> pd.DataFrame:
    """Labels for candidates where BOTH markets parse into contract terms."""
    cs = {(c.venue, c.market_id): c for c in parse_markets(markets)}
    rows = []
    for r in cands.itertuples():
        a, b = cs.get(("kalshi", r.kalshi_id)), cs.get(("polymarket", r.poly_id))
        if a is None or b is None:
            continue
        rows.append({"kalshi_id": r.kalshi_id, "poly_id": r.poly_id,
                     "label": relation(a, b), "label_source": "parser"})
    return pd.DataFrame(rows, columns=["kalshi_id", "poly_id", "label", "label_source"])


def load_hand_labels(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["kalshi_id", "poly_id", "label", "label_source"])
    h = pd.read_csv(path)
    h = h[h.label.isin(LABELS)]
    return h.assign(label_source="hand")[["kalshi_id", "poly_id", "label", "label_source"]]


def gold(markets: pd.DataFrame, cands: pd.DataFrame, hand_path: Path) -> pd.DataFrame:
    p = parser_labels(markets, cands)
    h = load_hand_labels(hand_path)
    g = pd.concat([h, p], ignore_index=True).drop_duplicates(["kalshi_id", "poly_id"])
    return g.merge(settlement(markets, g), on=["kalshi_id", "poly_id"], how="left")


def settlement(markets: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    res = markets.set_index(["venue", "market_id"]).result.to_dict()
    out = pairs[["kalshi_id", "poly_id"]].copy()
    rk = [res.get(("kalshi", k)) for k in out.kalshi_id]
    rp = [res.get(("polymarket", p)) for p in out.poly_id]
    out["settled_same"] = [(a == b) if a in ("yes", "no") and b in ("yes", "no") else np.nan
                           for a, b in zip(rk, rp)]
    return out


def settlement_consistent(label: str, settled_same) -> float:
    """1 if the settlement does not contradict the label, 0 if it does, NaN if unknown."""
    if settled_same is None or (isinstance(settled_same, float) and np.isnan(settled_same)):
        return np.nan
    if label == "same":
        return float(bool(settled_same))
    if label == "opposite":
        return float(not settled_same)
    return np.nan       # "different" pairs may settle either way


# ------------------------------------------------------------------------------ prompt

SYSTEM = """You compare two prediction-market contracts, A (Kalshi) and B (Polymarket), and \
decide how their YES outcomes relate. Read the resolution rules, not just the titles: what \
exactly is measured (headline vs core, month-on-month vs year-on-year, which country, which \
meeting or period), the threshold and whether it is inclusive ("above 3.6%" is not "exactly \
3.6%"; "more than 0.2%" may or may not include 0.2), rounding, the resolution source, and \
the dates. Relations:
- equivalent: every possible outcome makes both YES or both NO.
- complement: every possible outcome makes exactly one of them YES.
- a_implies_b / b_implies_a: one YES always implies the other YES, but not the reverse.
- overlapping: some outcomes make both YES, some make only one YES.
- disjoint: they can never both be YES, but both can be NO.
- unrelated: different underlying events or periods.
If a difference in rules could make them resolve differently in some realistic case, they are \
not equivalent. Be precise and brief."""

SCHEMA = {
    "type": "object",
    "properties": {
        "relation": {"type": "string", "enum": ["equivalent", "complement", "a_implies_b",
                                                 "b_implies_a", "overlapping", "disjoint",
                                                 "unrelated"]},
        "same_underlying": {"type": "boolean"},
        "material_differences": {"type": "array", "items": {"type": "string"}},
        "confidence": {"type": "number"},
    },
    "required": ["relation", "same_underlying", "material_differences", "confidence"],
    "additionalProperties": False,
}

RELATION_TO_LABEL = {"equivalent": "same", "complement": "opposite"}


def _market_block(name: str, m: pd.Series) -> str:
    rules = str(m.rules or "")[:RULES_CHARS]
    close = "" if pd.isna(m.close_time) else f"{m.close_time:%Y-%m-%d %H:%M} UTC"
    return f"Market {name}\nQuestion: {m.question}\nCloses: {close}\nRules: {rules}\n"


def build_prompt(k: pd.Series, p: pd.Series) -> str:
    return (_market_block("A (Kalshi)", k) + "\n" + _market_block("B (Polymarket)", p)
            + "\nHow does A's YES relate to B's YES?")


def cache_key(prompt: str, model: str) -> str:
    return hashlib.sha1(f"{PROMPT_VERSION}|{model}|{SYSTEM}|{prompt}".encode()).hexdigest()


def load_cache(path: Path) -> dict:
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["key"]] = r
    return out


def call_claude(client, prompt: str, model: str) -> dict:
    """One judgment. Structured output guarantees schema-valid JSON in the text block."""
    resp = client.beta.messages.create(
        model=model,
        max_tokens=8000,
        system=SYSTEM,
        messages=[{"role": "user", "content": prompt}],
        output_config={"effort": "medium",
                       "format": {"type": "json_schema", "schema": SCHEMA}},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if resp.stop_reason == "refusal":
        return {"error": "refusal"}
    text = next((b.text for b in resp.content if b.type == "text"), None)
    if text is None:
        return {"error": f"no text (stop_reason={resp.stop_reason})"}
    out = json.loads(text)
    out["usage_in"] = resp.usage.input_tokens
    out["usage_out"] = resp.usage.output_tokens
    out["model_used"] = resp.model
    return out


def judge(markets: pd.DataFrame, cands: pd.DataFrame, cache_path: Path,
          model: str = DEFAULT_MODEL, workers: int = 4, limit: int | None = None,
          dry_run: bool = False, client=None) -> pd.DataFrame:
    """Judge every candidate (cached). Returns one row per candidate with the LLM relation."""
    mk = markets.set_index(["venue", "market_id"])
    cache = load_cache(cache_path)
    todo, rows = [], []
    for r in cands.itertuples():
        k, p = mk.loc[("kalshi", r.kalshi_id)], mk.loc[("polymarket", r.poly_id)]
        prompt = build_prompt(k, p)
        key = cache_key(prompt, model)
        rows.append((r.kalshi_id, r.poly_id, key))
        if key not in cache:
            todo.append((key, prompt))
    if limit is not None:
        todo = todo[:limit]
    est_in = sum(len(SYSTEM) + len(pr) for _, pr in todo) / 3.5
    print(f"  {len(rows)} candidates, {len(rows) - len(todo)} cached, {len(todo)} to judge "
          f"(~{est_in / 1e6:.2f}M input tokens) with {model}")
    if todo and not dry_run:
        if client is None:
            import anthropic
            client = anthropic.Anthropic()
        lock = threading.Lock()
        cache_path.parent.mkdir(parents=True, exist_ok=True)

        def work(item):
            key, prompt = item
            try:
                res = call_claude(client, prompt, model)
            except Exception as e:  # keep going; failures are not cached
                print(f"    error: {type(e).__name__}: {str(e)[:120]}")
                return
            rec = {"key": key, "model": model, "prompt_version": PROMPT_VERSION, **res}
            with lock:
                with cache_path.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                cache[key] = rec

        done = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for _ in ex.map(work, todo):
                done += 1
                if done % 25 == 0:
                    print(f"    {done}/{len(todo)}")
    out = []
    for kid, pid, key in rows:
        rec = cache.get(key)
        if rec is None or "relation" not in rec:
            continue
        out.append({"kalshi_id": kid, "poly_id": pid, "llm_relation": rec["relation"],
                    "llm_label": RELATION_TO_LABEL.get(rec["relation"], "different"),
                    "llm_confidence": rec.get("confidence"),
                    "llm_differences": "; ".join(rec.get("material_differences", []))})
    return pd.DataFrame(out, columns=["kalshi_id", "poly_id", "llm_relation", "llm_label",
                                      "llm_confidence", "llm_differences"])


# --------------------------------------------------------------------------- evaluation


def text_predictions(cands: pd.DataFrame, matches: pd.DataFrame, use_flags: bool
                     ) -> pd.Series:
    """The naive matcher's one-to-one output, read as 'same'; everything else 'different'."""
    m = matches
    if use_flags:
        m = m[m["flags"].fillna("").map(lambda f: not [x for x in str(f).split(";")
                                                    if x and x != "RESOLVED_DIFFERENTLY"])]
    same = set(zip(m.kalshi_id, m.poly_id))
    return pd.Series(["same" if (k, p) in same else "different"
                      for k, p in zip(cands.kalshi_id, cands.poly_id)], index=cands.index)


def prf(y_true: pd.Series, y_pred: pd.Series, positive: set) -> dict:
    t, p = y_true.isin(positive), y_pred.isin(positive)
    # A tradable prediction only counts as correct if the direction is right too.
    correct = t & p & (y_true == y_pred)
    tp, fp, fn = int(correct.sum()), int((p & ~correct).sum()), int((t & ~correct).sum())
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * prec * rec / (prec + rec) if prec and rec and not np.isnan(prec + rec) else np.nan
    return {"tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "f1": f1}


def evaluate(cands: pd.DataFrame, g: pd.DataFrame, matches: pd.DataFrame,
             judged: pd.DataFrame | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = cands.merge(g, on=["kalshi_id", "poly_id"], how="inner")
    preds = {"text matcher": text_predictions(d, matches, False),
             "text matcher + risk flags": text_predictions(d, matches, True)}
    if judged is not None and len(judged):
        j = d.merge(judged, on=["kalshi_id", "poly_id"], how="left")
        preds["LLM judge"] = j.llm_label.fillna("missing").set_axis(d.index)
    rows = []
    for name, yp in preds.items():
        r = {"method": name, "labelled_pairs": len(d)}
        for tag, pos in (("tradable", {"same", "opposite"}), ("same", {"same"})):
            for k, v in prf(d.label, yp, pos).items():
                r[f"{tag}_{k}"] = v
        r["accuracy_3class"] = float((d.label == yp).mean())
        rows.append(r)
    conf = pd.DataFrame()
    if "LLM judge" in preds:
        conf = pd.crosstab(d.label.rename("gold"), preds["LLM judge"].rename("llm"))
    return pd.DataFrame(rows), conf


def candidate_recall(markets: pd.DataFrame, cands: pd.DataFrame) -> dict:
    """Share of all parser-tradable pairs that the candidate generator surfaces at all."""
    cs = parse_markets(markets)
    ks = [c for c in cs if c.venue == "kalshi"]
    ps = [c for c in cs if c.venue == "polymarket"]
    gold_pairs = {(a.market_id, b.market_id) for a in ks for b in ps
                  if relation(a, b) in ("same", "opposite")}
    got = set(zip(cands.kalshi_id, cands.poly_id))
    return {"tradable_pairs_in_universe": len(gold_pairs),
            "surfaced_by_candidates": len(gold_pairs & got)}
