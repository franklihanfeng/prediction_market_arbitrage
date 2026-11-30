"""Polymarket public market data (no API key needed).

Endpoints used (docs.polymarket.com):
    Gamma  GET /markets           market metadata, rules (description), token ids
    CLOB   GET /prices-history    price time series for one outcome token
The CLOB history is a single price per timestamp (no bid/ask). The backtest therefore adds
an assumed half-spread on Polymarket; see BacktestConfig.poly_half_spread.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Iterator

import pandas as pd

from .config import POLY_CLOB_BASE, POLY_GAMMA_BASE
from .http import CachedClient
from .schema import finalize_markets, finalize_quotes

CHUNK_SECONDS = 14 * 86400  # long ranges at fine fidelity can come back empty; chunk them


def _json_list(v) -> list:
    if isinstance(v, list):
        return v
    if isinstance(v, str) and v.startswith("["):
        return json.loads(v)
    return []


def _as_list(page) -> list:
    if isinstance(page, list):
        return page
    if isinstance(page, dict):  # tolerate {"data": [...]} / {"markets": [...]} wrappers
        for key in ("data", "markets", "results"):
            if isinstance(page.get(key), list):
                return page[key]
    return []


def _iso(day: str) -> str:
    return day if "T" in day else f"{day}T00:00:00Z"


def iter_markets(client: CachedClient, end_date_min: str, end_date_max: str, closed: bool = True,
                 page_size: int = 100, max_pages: int = 2000) -> Iterator[dict]:
    """Page through Gamma /markets until an empty page.

    Gamma caps `limit` (a short page does not mean the end), so we stop only on an empty page.
    """
    for page_no in range(max_pages):
        params = {"closed": str(closed).lower(), "limit": page_size, "offset": page_no * page_size,
                  "end_date_min": _iso(end_date_min), "end_date_max": _iso(end_date_max)}
        page = _as_list(client.get(f"{POLY_GAMMA_BASE}/markets", params))
        if not page:
            break
        if page_no and page_no % 50 == 0:
            print(f"    ...{page_no * page_size} Polymarket markets scanned")
        yield from page


def parse_market(m: dict) -> dict | None:
    outcomes = [str(o).lower() for o in _json_list(m.get("outcomes"))]
    tokens = _json_list(m.get("clobTokenIds"))
    if outcomes != ["yes", "no"] or len(tokens) != 2:
        return None  # only plain binary YES/NO markets are comparable to Kalshi
    result = None
    prices = [float(p) for p in _json_list(m.get("outcomePrices"))]
    if m.get("closed") and len(prices) == 2:
        if prices[0] >= 0.99:
            result = "yes"
        elif prices[1] >= 0.99:
            result = "no"
    return {
        "venue": "polymarket",
        "market_id": m.get("conditionId") or str(m.get("id")),
        "event_id": m.get("slug"),
        "question": m.get("question") or "",
        "rules": m.get("description") or "",
        "close_time": m.get("endDate") or m.get("closedTime"),
        "result": result,
        "volume": m.get("volumeNum", m.get("volume")),
        "yes_token": tokens[0],
        "no_token": tokens[1],
        "series": None,
    }


def fetch_markets(client: CachedClient, keywords: list[str], end_date_min: str,
                  end_date_max: str, closed: bool = True) -> pd.DataFrame:
    kws = [k.lower() for k in keywords]
    rows, scanned, kw_hits = [], 0, 0
    for m in iter_markets(client, end_date_min, end_date_max, closed):
        scanned += 1
        text = f"{m.get('question', '')} {m.get('slug', '')}".lower()
        if kws and not any(k in text for k in kws):
            continue
        kw_hits += 1
        row = parse_market(m)
        if row:
            rows.append(row)
    print(f"  scanned {scanned}, keyword matches {kw_hits}, binary YES/NO {len(rows)}")
    return finalize_markets(rows)


def parse_history(market_id: str, history: list[dict]) -> list[dict]:
    return [{"venue": "polymarket", "market_id": market_id,
             "ts": datetime.fromtimestamp(int(h["t"]), tz=timezone.utc),
             "yes_bid": None, "yes_ask": None, "price": float(h["p"])} for h in history or []]


def fetch_history(client: CachedClient, market_id: str, yes_token: str, start: int, end: int,
                  fidelity_minutes: int = 60) -> pd.DataFrame:
    rows: list[dict] = []
    for a in range(start, end, CHUNK_SECONDS):
        params = {"market": yes_token, "startTs": a, "endTs": min(a + CHUNK_SECONDS, end),
                  "fidelity": fidelity_minutes}
        page = client.get(f"{POLY_CLOB_BASE}/prices-history", params) or {}
        rows += parse_history(market_id, page.get("history"))
    return finalize_quotes(rows)
