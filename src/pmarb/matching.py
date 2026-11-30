"""Pair Kalshi and Polymarket markets that resolve on the same outcome.

Two signals, combined:
1. Rules: extract a structured key from each question (topic, numeric threshold, direction)
   and require the keys to agree and the resolution dates to be close.
2. Text: TF-IDF cosine similarity of the normalised questions.
Then pairs are assigned one-to-one, greedily by score, and every pair gets resolution-risk
flags (wording differences that could make the two markets settle differently).
Matches are candidates for human review, not ground truth: see reports/matches.csv.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import MATCH, MatchConfig

TOPICS = {
    "fed": r"\b(fed|fomc|federal reserve|fed funds|interest rates?)\b",
    "cpi": r"\b(cpi|inflation|consumer price)\b",
    "recession": r"\brecession\b",
    "gdp": r"\bgdp\b",
    "unemployment": r"\b(unemployment|jobless)\b",
    "election": r"\b(election|elected|win the|nominee|presiden\w*|senate|governor|mayor)\b",
}
DIRECTIONS = [
    ("cut", r"\b(cut|cuts|decrease[sd]?|lower(s|ed)?|reduce[sd]?)\b"),
    ("hike", r"\b(hike[sd]?|raise[sd]?|increase[sd]?)\b"),
    ("hold", r"\b(hold|holds|no change|unchanged|pause[sd]?|maintain)\b"),
    ("above", r"(\babove\b|\bover\b|\bmore than\b|\bgreater than\b|\bhigher than\b|>|\bat least\b|\bor more\b|≥)"),
    ("below", r"(\bbelow\b|\bunder\b|\bless than\b|\blower than\b|<|\bor less\b|≤)"),
]
INCLUSIVE = r"(\bor (more|higher|above)\b|\bat least\b|≥|\bor (less|lower|below)\b|\bat most\b|≤)"
SOURCES = {
    "bls": r"\b(bureau of labor statistics|bls)\b",
    "fed": r"\b(federal reserve|fomc|federal open market committee)\b",
    "bea": r"\b(bureau of economic analysis|bea)\b",
    "nber": r"\bnber\b",
    "ap": r"\b(associated press|\bap\b)",
}
NUM = re.compile(r"(-?\d+(?:\.\d+)?)\s*(%|bps|basis points|bp)?")
STOP = re.compile(r"\b(will|the|be|in|of|on|by|a|an|to|for|after|at|its|is|what|how|much)\b")
MONTHS = r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\b"


MONTH_FULL = {"jan": "january", "feb": "february", "mar": "march", "apr": "april",
              "jun": "june", "jul": "july", "aug": "august", "sep": "september",
              "sept": "september", "oct": "october", "nov": "november", "dec": "december"}
# Venue-specific phrasings mapped to one vocabulary before comparing text.
CANON = [
    (r"\b(\d+(?:\.\d+)?)\s*(bps|bp|basis points)\b", r"\1 bps"),
    (r"\b(fomc|federal reserve|fed funds rate|fed decision|interest rates?)\b", "fed"),
    (r"\b(decrease[sd]?|lower(s|ed)?|reduce[sd]?|cuts)\b", "cut"),
    (r"\b(no change|unchanged|pause[sd]?|holds)\b", "hold"),
    (r"\b(increase[sd]?|raise[sd]?|hikes)\b", "hike"),
    (r"\b(year over year|yoy|annual)\b", "yoy"),
    (r"\b(inflation|consumer price index)\b", "cpi"),
]


def normalize(text: str) -> str:
    t = (text or "").lower().replace("—", " ").replace("–", " ").replace(",", "")
    t = re.sub(r"[^\w%.<>≥≤$ ]", " ", t)
    t = re.sub(r"(?<=\D)\.|\.(?=\D|$)", " ", t)  # drop sentence dots, keep 2.9
    return re.sub(r"\s+", " ", t).strip()


def canonical(text: str) -> str:
    t = normalize(text)
    t = re.sub(r"\b(" + "|".join(MONTH_FULL) + r")\b", lambda m: MONTH_FULL[m.group(1)], t)
    for pat, rep in CANON:
        t = re.sub(pat, rep, t)
    t = STOP.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()


@dataclass(frozen=True)
class Key:
    topic: str | None
    direction: str | None
    numbers: tuple[float, ...]


def extract_key(question: str) -> Key:
    q = normalize(question)
    topic = next((name for name, pat in TOPICS.items() if re.search(pat, q)), None)
    direction = next((name for name, pat in DIRECTIONS if re.search(pat, q)), None)
    q_nodates = re.sub(r"\b(19|20)\d{2}\b", " ", q)
    q_nodates = re.sub(MONTHS + r"\s+\d{1,2}(st|nd|rd|th)?\b", " ", q_nodates)
    nums = []
    for val, unit in NUM.findall(q_nodates):
        v = float(val)
        if unit in ("bps", "basis points", "bp"):
            v = v / 100.0  # express in percentage points
        nums.append(round(v, 4))
    return Key(topic, direction, tuple(sorted(set(nums))))


def keys_compatible(a: Key, b: Key) -> bool:
    if a.topic is None or a.topic != b.topic:
        return False
    if a.direction and b.direction and a.direction != b.direction:
        return False
    if a.numbers and b.numbers and a.numbers != b.numbers:
        return False
    return True


def _rounding(text: str) -> str | None:
    if re.search(r"\b(unrounded|not rounded|without rounding)\b", text):
        return "unrounded"
    if re.search(r"\bround(ed|ing)?\b", text):
        return "rounded"
    return None


def resolution_flags(k: pd.Series, p: pd.Series) -> list[str]:
    flags = []
    if pd.notna(k.close_time) and pd.notna(p.close_time):
        gap_h = abs((k.close_time - p.close_time).total_seconds()) / 3600
        if gap_h > 24:
            flags.append(f"close_gap_{gap_h:.0f}h")
    kq, pq = normalize(k.question + " " + k.rules), normalize(p.question + " " + p.rules)
    if bool(re.search(INCLUSIVE, kq)) != bool(re.search(INCLUSIVE, pq)):
        flags.append("threshold_inclusivity_differs")
    ks = {s for s, pat in SOURCES.items() if re.search(pat, kq)}
    ps = {s for s, pat in SOURCES.items() if re.search(pat, pq)}
    if ks and ps and ks != ps:
        flags.append("resolution_source_differs")
    if _rounding(kq) != _rounding(pq):
        flags.append("rounding_rule_differs")
    if re.search(r"50.?50", pq) or re.search(r"50.?50", kq):
        flags.append("has_50_50_clause")
    if k.result in ("yes", "no") and p.result in ("yes", "no") and k.result != p.result:
        flags.append("RESOLVED_DIFFERENTLY")
    return flags


def match_markets(kalshi: pd.DataFrame, poly: pd.DataFrame, cfg: MatchConfig = MATCH
                  ) -> pd.DataFrame:
    cols = ["kalshi_id", "poly_id", "kalshi_question", "poly_question", "text_score",
            "close_gap_days", "flags"]
    if kalshi.empty or poly.empty:
        return pd.DataFrame(columns=cols)
    kalshi = kalshi.reset_index(drop=True)
    poly = poly.reset_index(drop=True)

    def clean(s: pd.Series) -> list[str]:
        return [canonical(x) for x in s.fillna("")]

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    vec.fit(clean(kalshi.question) + clean(poly.question))
    sim = cosine_similarity(vec.transform(clean(kalshi.question)), vec.transform(clean(poly.question)))

    kkeys = [extract_key(q) for q in kalshi.question]
    pkeys = [extract_key(q) for q in poly.question]
    kc = kalshi.close_time.values.astype("datetime64[s]").astype("int64")
    pc = poly.close_time.values.astype("datetime64[s]").astype("int64")
    gap_days = np.abs(kc[:, None] - pc[None, :]) / 86400.0

    cands = []
    for i, j in zip(*np.nonzero(sim >= cfg.min_text_score)):
        if gap_days[i, j] > cfg.max_close_gap_days or not keys_compatible(kkeys[i], pkeys[j]):
            continue
        cands.append((float(sim[i, j]), i, j))
    cands.sort(reverse=True)

    used_k, used_p, rows = set(), set(), []
    for score, i, j in cands:
        if i in used_k or j in used_p:
            continue
        used_k.add(i)
        used_p.add(j)
        k, p = kalshi.loc[i], poly.loc[j]
        rows.append({"kalshi_id": k.market_id, "poly_id": p.market_id,
                     "kalshi_question": k.question, "poly_question": p.question,
                     "text_score": round(score, 3), "close_gap_days": round(gap_days[i, j], 2),
                     "flags": ";".join(resolution_flags(k, p))})
    return pd.DataFrame(rows, columns=cols).sort_values("text_score", ascending=False,
                                                        ignore_index=True)
