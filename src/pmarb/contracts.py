"""Parse market questions into contract terms, so equivalence is decided on terms, not words.

A contract is (family, outcome set). The family pins down WHAT is measured:
    indicator   cpi_mom / cpi_yoy / core_cpi_mom / core_cpi_yoy / gdp_qoq / fed_decision
    region      us (others are parsed so they can be excluded)
    period      e.g. 2026-09 for a CPI month, 2026Q3 for GDP, 2026-10 for an FOMC meeting
The outcome set is an interval of integer "ticks" of the published number:
    CPI and GDP are published to one decimal, so 3.7% -> tick 37
    Fed decisions move in 25bp steps, so a 25bp cut -> tick -1
Kalshi lists thresholds ("more than 3.7%" -> ticks [38, inf)); Polymarket lists brackets
("be 3.7%" -> [37, 37]). Two contracts can only be combined into a locked-in trade when
their families are identical and their outcome sets line up exactly.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import pandas as pd

INF = math.inf
MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


@dataclass(frozen=True)
class Family:
    indicator: str
    region: str
    period: str


@dataclass(frozen=True)
class Contract:
    venue: str
    market_id: str
    family: Family
    lo: float          # inclusive lower tick (-inf allowed)
    hi: float          # inclusive upper tick (+inf allowed)
    notes: tuple[str, ...] = field(default=())

    def complement_of(self, other: "Contract") -> bool:
        if self.family != other.family:
            return False
        if other.lo == -INF and other.hi < INF:
            return self.lo == other.hi + 1 and self.hi == INF
        if other.hi == INF and other.lo > -INF:
            return self.hi == other.lo - 1 and self.lo == -INF
        return False


def _tick(x: str) -> int:
    return int(round(float(x) * 10))


def _month_period(month_word: str, close_time) -> str:
    """Reference month of a data release; the year is the one before the release date."""
    m = MONTHS[month_word[:3].lower()]
    ct = pd.Timestamp(close_time)
    year = ct.year if m <= ct.month else ct.year - 1
    return f"{year}-{m:02d}"


# ----------------------------------------------------------------------------- Kalshi

def parse_kalshi(market_id: str, question: str, close_time) -> Contract | None:
    q = question
    tick = re.search(r"-T(-?\d+(?:\.\d+)?)$", market_id)
    m = re.match(r"(KX[A-Z]+)-(\d{2})([A-Z]{3})", market_id)
    if not m:
        return None
    series, yy, mon = m.group(1), int(m.group(2)), m.group(3).lower()
    if series in ("KXCPI", "KXCPIYOY", "KXCPICORE", "KXCPICOREYOY") and tick:
        ind = {"KXCPI": "cpi_mom", "KXCPIYOY": "cpi_yoy", "KXCPICORE": "core_cpi_mom",
               "KXCPICOREYOY": "core_cpi_yoy"}[series]
        fam = Family(ind, "us", f"20{yy}-{MONTHS[mon]:02d}")
        return Contract("kalshi", market_id, fam, _tick(tick.group(1)) + 1, INF)  # "more than"
    if series == "KXGDP" and tick:
        qm = re.search(r"\bQ([1-4])\s+(\d{4})", q)
        if not qm:
            return None
        fam = Family("gdp_qoq", "us", f"{qm.group(2)}Q{qm.group(1)}")
        return Contract("kalshi", market_id, fam, _tick(tick.group(1)) + 1, INF)
    if series == "KXFEDDECISION":
        code = market_id.rsplit("-", 1)[-1]
        sets = {"H0": (0, 0), "C25": (-1, -1), "H25": (1, 1), "C26": (-INF, -2), "H26": (2, INF)}
        if code not in sets:
            return None
        lo, hi = sets[code]
        fam = Family("fed_decision", "us", f"20{yy}-{MONTHS[mon]:02d}")
        notes = ("assumes 25bp steps",) if code in ("C26", "H26") else ()
        return Contract("kalshi", market_id, fam, lo, hi, notes)
    return None


# ------------------------------------------------------------------------- Polymarket

REGIONS = ["argentina", "argentinian", "brazil", "brazilian", "ipca", "indec", "china", "uk", "mexico", "germany", "eurozone", "canada", "japan",
           "south korea", "india", "brazil", "australia", "bank of england", "bank of mexico",
           "ecb", "bank of japan", "bank of canada"]


def _region(q: str, rules: str = "") -> str:
    """Country the market is about. Polymarket sometimes names it only in the rules
    ("Will annual inflation increase by less than 24% in December?" is Argentina's)."""
    text = f"{q} {rules[:400]}".lower()
    for r in REGIONS:
        if re.search(rf"\b{r}\b", text):
            return r
    return "us"


def _interval(q: str) -> tuple[float, float, tuple[str, ...]] | None:
    """Outcome interval (ticks) from bracket wording; None if not a recognised bracket."""
    n = r"(-?\d+(?:\.\d+)?)%?"
    ql = q.lower()
    if m := re.search(rf"between {n} and {n}", ql):
        # Polymarket GDP rule: a value exactly on a boundary goes to the higher bracket,
        # so "between 2.5% and 3.0%" covers 2.5 .. 2.9.
        return _tick(m.group(1)), _tick(m.group(2)) - 1, ("boundary goes to higher bracket",)
    if m := re.search(rf"stay flat \({n}\) or decrease", ql):
        return -INF, _tick(m.group(1)), ()
    if m := re.search(rf"{n} or (more|higher|above)|at least {n}", ql):
        v = m.group(1) or m.group(3)
        return _tick(v), INF, ()
    if m := re.search(rf"{n} or (less|lower|below)|less than or equal to {n}|≤\s*{n}", ql):
        v = m.group(1) or m.group(3) or m.group(4)
        return -INF, _tick(v), ()
    if m := re.search(rf"(greater|more) than {n}", ql):
        return _tick(m.group(2)) + 1, INF, ("strict '>'; boundary rule unclear",)
    if m := re.search(rf"less than {n}", ql):
        return -INF, _tick(m.group(1)) - 1, ("strict '<'; boundary rule unclear",)
    if m := re.search(rf"\b(be|by) {n}(?: in| over)", ql):
        t = _tick(m.group(2))
        return t, t, ()
    return None


def parse_polymarket(market_id: str, question: str, close_time,
                     rules: str = "") -> Contract | None:
    q = question
    ql = q.lower()
    region = _region(q, rules or "")
    # Fed decisions
    if re.search(r"\bfed\b", ql) and "meeting" in ql and region == "us":
        mm = re.search(r"after (?:the )?(\w+) (\d{4}) meeting", ql)
        if not mm or mm.group(1)[:3] not in MONTHS:
            return None
        fam = Family("fed_decision", "us", f"{mm.group(2)}-{MONTHS[mm.group(1)[:3]]:02d}")
        if "no change" in ql:
            return Contract("polymarket", market_id, fam, 0, 0)
        up = bool(re.search(r"\b(increase|hike|raise)", ql))
        down = bool(re.search(r"\b(decrease|cut|lower)", ql))
        if up == down:
            return None
        if "50+" in ql:
            lo, hi = (2, INF) if up else (-INF, -2)
            return Contract("polymarket", market_id, fam, lo, hi, ("assumes 25bp steps",))
        if re.search(r"\b25 ?bps\b", ql):
            t = 1 if up else -1
            return Contract("polymarket", market_id, fam, t, t)
        return None
    # CPI
    month = re.search(r"\bin (january|february|march|april|may|june|july|august|september|"
                      r"october|november|december)\b", ql)
    if month and region == "us" and ("inflation" in ql or "cpi" in ql):
        if "core cpi yoy" in ql:
            ind = "core_cpi_yoy"
        elif "core cpi mom" in ql:
            ind = "core_cpi_mom"
        elif ql.startswith("will monthly inflation"):
            ind = "cpi_mom"
        elif ql.startswith("will annual inflation"):
            ind = "cpi_yoy"
        else:
            return None
        iv = _interval(q)
        if iv is None:
            return None
        fam = Family(ind, "us", _month_period(month.group(1), close_time))
        return Contract("polymarket", market_id, fam, iv[0], iv[1], iv[2])
    # GDP
    if (gm := re.search(r"\bgdp growth in q([1-4]) (\d{4})", ql)) and region == "us":
        iv = _interval(q)
        if iv is None:
            return None
        fam = Family("gdp_qoq", "us", f"{gm.group(2)}Q{gm.group(1)}")
        return Contract("polymarket", market_id, fam, iv[0], iv[1], iv[2])
    return None


def parse_markets(markets: pd.DataFrame) -> list[Contract]:
    out = []
    for r in markets.itertuples():
        if r.venue == "kalshi":
            c = parse_kalshi(r.market_id, r.question or "", r.close_time)
        else:
            rules = getattr(r, "rules", "") or ""
            c = parse_polymarket(r.market_id, r.question or "", r.close_time,
                                 rules if isinstance(rules, str) else "")
        if c is not None:
            out.append(c)
    return out
