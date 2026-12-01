"""Kalshi public market data (no API key needed for these read endpoints).

Endpoints used (Trade API v2, docs.kalshi.com):
    GET /markets                                         list markets (cursor pagination)
    GET /historical/markets                              markets settled before Kalshi's
                                                         historical cutoff (same shape)
    GET /series/{series}/markets/{ticker}/candlesticks   OHLC of bid/ask/trade per period
    GET /historical/markets/{ticker}/candlesticks        same, for markets settled before
                                                         Kalshi's historical cutoff
Prices come back in cents (ints) or, in newer responses, as "*_dollars" strings. Both are
handled.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterator

import pandas as pd

from .config import KALSHI_BASE
from .http import CachedClient
from .schema import finalize_markets, finalize_quotes

PERIOD_MINUTES = {"1m": 1, "1h": 60, "1d": 1440}
# Max candles per request is limited; chunk long ranges.
CHUNK_SECONDS = {1: 2 * 86400, 60: 100 * 86400, 1440: 3000 * 86400}


def _dollars(obj: dict | None, key: str) -> float | None:
    """Read a price as dollars from either `key` (cents) or `key_dollars` (string)."""
    if not obj:
        return None
    if obj.get(f"{key}_dollars") not in (None, ""):
        return float(obj[f"{key}_dollars"])
    v = obj.get(key)
    return None if v is None else float(v) / 100.0


def iter_markets(client: CachedClient, series_ticker: str | None, status: str | None = "settled",
                 limit: int = 1000, historical: bool = False, extra: dict | None = None
                 ) -> Iterator[dict]:
    """Page through /markets (or /historical/markets, which takes no status filter)."""
    cursor = None
    path = "/historical/markets" if historical else "/markets"
    while True:
        params = {"limit": limit, **(extra or {})}
        if series_ticker:
            params["series_ticker"] = series_ticker
        if status and not historical:
            params["status"] = status
        if cursor:
            params["cursor"] = cursor
        page = client.get(f"{KALSHI_BASE}{path}", params) or {}
        yield from page.get("markets", [])
        cursor = page.get("cursor")
        if not cursor:
            break


def parse_market(m: dict, series_ticker: str | None = None) -> dict:
    title = m.get("title") or ""
    sub = m.get("yes_sub_title") or m.get("subtitle") or ""
    question = f"{title} — {sub}" if sub and sub not in title else title
    rules = " ".join(x for x in (m.get("rules_primary"), m.get("rules_secondary")) if x)
    result = (m.get("result") or "").lower() or None
    return {
        "venue": "kalshi",
        "market_id": m["ticker"],
        "event_id": m.get("event_ticker"),
        "question": question,
        "rules": rules,
        "close_time": m.get("close_time") or m.get("expiration_time"),
        "result": result if result in ("yes", "no") else None,
        "volume": _num(m.get("volume_fp", m.get("volume"))),
        "yes_token": None,
        "no_token": None,
        "series": series_ticker or m.get("series_ticker"),
    }


def _num(v) -> float | None:
    """Volume comes as an int (`volume`) or a fixed-point string (`volume_fp`)."""
    try:
        return None if v in (None, "") else float(v)
    except (TypeError, ValueError):
        return None


def fetch_markets(client: CachedClient, series: list[str], status: str | None = "settled",
                  include_historical: bool = False) -> pd.DataFrame:
    rows = [parse_market(m, s) for s in series for m in iter_markets(client, s, status)]
    if include_historical:
        rows += [parse_market(m, s) for s in series
                 for m in iter_markets(client, s, None, historical=True)]
    return finalize_markets(rows)


def parse_candles(ticker: str, candles: list[dict]) -> list[dict]:
    out = []
    for c in candles or []:
        bid = _dollars(c.get("yes_bid"), "close")
        ask = _dollars(c.get("yes_ask"), "close")
        px = _dollars(c.get("price"), "close")
        out.append({
            "venue": "kalshi", "market_id": ticker,
            "ts": datetime.fromtimestamp(int(c["end_period_ts"]), tz=timezone.utc),
            "yes_bid": bid, "yes_ask": ask, "price": px,
        })
    return out


def fetch_candles(client: CachedClient, series_ticker: str, ticker: str, start: int, end: int,
                  period: str = "1h") -> pd.DataFrame:
    minutes = PERIOD_MINUTES[period]
    step = CHUNK_SECONDS[minutes]
    rows: list[dict] = []
    for a in range(start, end, step):
        params = {"start_ts": a, "end_ts": min(a + step, end), "period_interval": minutes}
        page = client.get(f"{KALSHI_BASE}/series/{series_ticker}/markets/{ticker}/candlesticks",
                          params)
        candles = (page or {}).get("candlesticks") or []
        if not candles:  # settled before the live/historical cutoff
            page = client.get(f"{KALSHI_BASE}/historical/markets/{ticker}/candlesticks", params)
            candles = (page or {}).get("candlesticks") or []
        rows += parse_candles(ticker, candles)
    return finalize_quotes(rows)
