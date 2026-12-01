"""Scheduled macro news: CPI releases and FOMC decisions (UTC timestamps).

Two sources, merged:
  1. A seed calendar checked against the official schedules (federalreserve.gov FOMC
     calendar; bls.gov CPI release schedule). FOMC statements come out at 2:00 pm ET on the
     second day of the meeting; CPI at 8:30 am ET.
  2. Release times read off the data: Kalshi CPI markets close one minute before the 8:30
     release, so every CPI market's close time marks a release. This covers releases the
     seed list leaves out (for example the 2025 schedule that moved during the shutdown).
"""

from __future__ import annotations

import pandas as pd

ET = "America/New_York"

# Second day of each scheduled FOMC meeting (federalreserve.gov/monetarypolicy/fomccalendars.htm).
FOMC_DECISION_DAYS = [
    "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18", "2025-07-30", "2025-09-17",
    "2025-10-29", "2025-12-10",
    "2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17", "2026-07-29", "2026-09-16",
    "2026-10-28", "2026-12-09",
]

# CPI release days confirmed on bls.gov (reference month -> release day). Others come from data.
CPI_RELEASE_DAYS = {
    "2026-08": "2026-09-11",
    "2026-09": "2026-10-14",
    "2026-10": "2026-11-10",
    "2026-11": "2026-12-10",
}


def _et(day: str, hhmm: str) -> pd.Timestamp:
    return pd.Timestamp(f"{day} {hhmm}").tz_localize(ET).tz_convert("UTC")


def seed_calendar() -> pd.DataFrame:
    rows = [{"event": "fomc", "ts": _et(d, "14:00"), "label": f"FOMC {d}"}
            for d in FOMC_DECISION_DAYS]
    rows += [{"event": "cpi", "ts": _et(d, "08:30"), "label": f"CPI {ref} (released {d})"}
             for ref, d in CPI_RELEASE_DAYS.items()]
    return pd.DataFrame(rows)


def cpi_from_kalshi(markets: pd.DataFrame) -> pd.DataFrame:
    """CPI release times implied by Kalshi CPI market close times (close + 1 minute)."""
    k = markets[(markets.venue == "kalshi")
                & markets.market_id.astype(str).str.match(r"KXCPI(YOY|CORE|COREYOY)?-")]
    ts = (k.close_time.dropna() + pd.Timedelta(minutes=1)).dt.floor("min").unique()
    return pd.DataFrame({"event": "cpi", "ts": pd.to_datetime(ts, utc=True),
                         "label": [f"CPI (Kalshi close {t:%Y-%m-%d})" for t in
                                   pd.to_datetime(ts, utc=True)]})


def calendar(markets: pd.DataFrame | None = None) -> pd.DataFrame:
    cal = seed_calendar()
    if markets is not None and len(markets):
        cal = pd.concat([cal, cpi_from_kalshi(markets)], ignore_index=True)
    cal["ts"] = pd.to_datetime(cal.ts, utc=True)
    # The same release from both sources: keep the seed row.
    cal = cal.sort_values("ts")
    cal = cal[~(cal.ts.diff().abs() < pd.Timedelta(hours=1)) | (cal.event != cal.event.shift())]
    return cal.drop_duplicates(["event", "ts"]).reset_index(drop=True)
