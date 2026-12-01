"""Fed-funds-futures-implied FOMC probabilities, following CME FedWatch's published method.

A 30-day fed funds future for month m settles at 100 - (average effective fed funds rate
over month m). For a meeting on day d of month m (new rate effective the next day):

    R_m   = 100 - F_m                    average rate over month m
    r0    = rate before the meeting      (100 - F_{m-1}, or the EFFR when no contract)
    r1    = rate after the meeting:      R_m = (d/N)·r0 + ((N-d)/N)·r1
            when fewer than 7 days are left in the month this is badly conditioned, so,
            like FedWatch, use the next month's contract instead: r1 = 100 - F_{m+1}

The expected move (r1 - r0) / 25bp is split between the two neighbouring 25bp steps
(FedWatch's binary tree for one meeting). Only valid for the next meeting, or when
the months before a meeting contain no other meeting; `meeting_probs` checks that.

Reference: CME Group, "Understanding the CME Group FedWatch Tool methodology".
"""

from __future__ import annotations

import calendar
import math

import numpy as np
import pandas as pd

MONTH_CODES = "FGHJKMNQUVXZ"


def contract_code(year: int, month: int) -> str:
    """Yahoo-style symbol for the 30-day fed funds future of a month, e.g. ZQV26.CBT."""
    return f"ZQ{MONTH_CODES[month - 1]}{year % 100:02d}.CBT"


def step_probs(expected_move_bp: float, step: float = 25.0) -> dict[int, float]:
    """Split an expected move between the two nearest multiples of 25bp."""
    x = expected_move_bp / step
    lo = math.floor(x)
    frac = x - lo
    out = {lo: 1 - frac}
    if frac > 1e-9:
        out[lo + 1] = frac
    return out


def implied_move_bp(meeting: pd.Timestamp, f_prev: float | None, f_month: float,
                    f_next: float | None, effr: float | None = None) -> float | None:
    """Expected change in the policy rate at `meeting`, in basis points."""
    n = calendar.monthrange(meeting.year, meeting.month)[1]
    d = meeting.day
    r0 = 100 - f_prev if f_prev is not None and not np.isnan(f_prev) else effr
    if r0 is None or np.isnan(r0):
        return None
    if n - d < 7:
        if f_next is None or np.isnan(f_next):
            return None
        r1 = 100 - f_next
    else:
        rm = 100 - f_month
        r1 = (rm - (d / n) * r0) * n / (n - d)
    return 100 * (r1 - r0)


def meeting_probs(futures: pd.DataFrame, meetings: list[pd.Timestamp],
                  effr: pd.Series | None = None) -> pd.DataFrame:
    """Daily implied probabilities of each 25bp step for each meeting.

    futures: columns date, year, month, settle (one row per contract per day).
    effr: daily effective fed funds rate (percent), used as the pre-meeting rate when the
    previous month's contract is missing or that month held another meeting.
    Returns rows: meeting, date, step (-2 = cut 50, -1 = cut 25, 0 = hold, ...), prob.
    """
    f = futures.copy()
    f["date"] = pd.to_datetime(f.date).dt.normalize()
    piv = f.pivot_table(index="date", columns=["year", "month"], values="settle")
    meetings = sorted(pd.Timestamp(m).tz_localize(None) if pd.Timestamp(m).tzinfo else
                      pd.Timestamp(m) for m in meetings)
    rows = []
    for i, mt in enumerate(meetings):
        first = mt.replace(day=1)
        prev = first - pd.Timedelta(days=1)
        nxt = first + pd.offsets.MonthBegin(1)
        key, prev_key, next_key = (mt.year, mt.month), (prev.year, prev.month), (nxt.year, nxt.month)
        if key not in piv.columns:
            continue
        # 100 - F_{m-1} is the pre-meeting rate only if month m-1 held no other meeting.
        prev_ok = prev_key in piv.columns and not any(
            (m.year, m.month) == prev_key for m in meetings[:i])
        for date, row in piv.iterrows():
            if date >= mt.normalize():
                continue
            fp = row[prev_key] if prev_ok else None
            fn = row[next_key] if next_key in piv.columns else None
            e = None
            if effr is not None and len(effr) and _no_meeting_between(meetings, date, mt):
                e_s = effr[effr.index <= date]
                e = float(e_s.iloc[-1]) if len(e_s) else None
            mv = implied_move_bp(mt, fp, row[key], fn, e)
            if mv is None or np.isnan(mv):
                continue
            for s_, p in step_probs(mv).items():
                rows.append({"meeting": mt, "date": date, "step": s_, "prob": p,
                             "expected_move_bp": mv})
    return pd.DataFrame(rows)


def _no_meeting_between(meetings, date, mt) -> bool:
    return not any(date < m < mt for m in meetings)


def prob_of_interval(mp: pd.DataFrame, lo: float, hi: float) -> pd.DataFrame:
    """Probability that the decision falls in [lo, hi] steps, per meeting and date."""
    sel = mp[(mp.step >= lo) & (mp.step <= hi)]
    return (sel.groupby(["meeting", "date"]).prob.sum()
            .reindex(mp.groupby(["meeting", "date"]).size().index, fill_value=0.0)
            .rename("prob").reset_index())
