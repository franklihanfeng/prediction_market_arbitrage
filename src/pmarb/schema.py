"""Common tables both venues are normalised into.

markets: one row per binary market
    venue, market_id, event_id, question, rules, close_time (UTC), result ('yes'/'no'/None),
    volume, yes_token, no_token, series

quotes: one row per (venue, market_id, ts)
    venue, market_id, ts (UTC), yes_bid, yes_ask, price   (dollars; NaN when unknown)
"""

from __future__ import annotations

import pandas as pd

MARKET_COLS = ["venue", "market_id", "event_id", "question", "rules", "close_time", "result",
               "volume", "yes_token", "no_token", "series"]
QUOTE_COLS = ["venue", "market_id", "ts", "yes_bid", "yes_ask", "price"]


def empty_markets() -> pd.DataFrame:
    return pd.DataFrame(columns=MARKET_COLS)


def empty_quotes() -> pd.DataFrame:
    return pd.DataFrame(columns=QUOTE_COLS)


def finalize_markets(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=MARKET_COLS) if rows else empty_markets()
    df["close_time"] = pd.to_datetime(df["close_time"], utc=True, errors="coerce")
    return df.drop_duplicates(["venue", "market_id"]).reset_index(drop=True)


def finalize_quotes(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=QUOTE_COLS) if rows else empty_quotes()
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    for c in ("yes_bid", "yes_ask", "price"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.sort_values(["venue", "market_id", "ts"]).reset_index(drop=True)
