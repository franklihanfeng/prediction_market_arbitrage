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
import requests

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


# Gamma refuses offsets past roughly 2,000 (HTTP 422), so one query can't page through
# everything. We query by topic tag, and split the date window when a query is truncated.
OFFSET_CAP = 2000
TAG_KEYWORDS = ["fed", "fomc", "interest-rate", "rates", "cpi", "inflation", "recession", "gdp",
                "economy", "economic", "macro", "jobs", "unemployment"]


def _get_or_none(client: CachedClient, url: str, params: dict):
    """GET that returns None on a 422 (Gamma's answer to an offset past its cap)."""
    try:
        return client.get(url, params)
    except requests.HTTPError as e:
        if e.response is not None and e.response.status_code == 422:
            return None
        raise


def find_tags(client: CachedClient, keywords: list[str] = TAG_KEYWORDS, page_size: int = 500
              ) -> list[dict]:
    """Gamma tags whose slug or label mentions one of the keywords."""
    tags, offset = [], 0
    while offset <= OFFSET_CAP:
        page = _as_list(_get_or_none(client, f"{POLY_GAMMA_BASE}/tags",
                                     {"limit": page_size, "offset": offset}))
        if not page:
            break
        tags += page
        offset += page_size
    out = []
    for t in tags:
        text = f"{t.get('slug', '')} {t.get('label', '')}".lower()
        if any(k in text for k in keywords):
            out.append({"id": t.get("id"), "slug": t.get("slug"), "label": t.get("label")})
    return out


def _scan_window(client, base: dict, t0: pd.Timestamp, t1: pd.Timestamp, page_size: int,
                 depth: int = 0) -> Iterator[dict]:
    got, truncated = [], False
    for offset in range(0, OFFSET_CAP + page_size, page_size):
        params = {**base, "limit": page_size, "offset": offset,
                  "end_date_min": t0.strftime("%Y-%m-%dT%H:%M:%SZ"),
                  "end_date_max": t1.strftime("%Y-%m-%dT%H:%M:%SZ")}
        raw = _get_or_none(client, f"{POLY_GAMMA_BASE}/markets", params)
        if raw is None:
            if offset == 0:
                raise RuntimeError(f"Gamma rejected the query itself (HTTP 422): {params}")
            truncated = True
            break
        page = _as_list(raw)
        if not page:
            break
        got += page
    else:
        truncated = True
    if truncated and (t1 - t0) > pd.Timedelta(hours=2) and depth < 16:
        mid = t0 + (t1 - t0) / 2
        yield from _scan_window(client, base, t0, mid, page_size, depth + 1)
        yield from _scan_window(client, base, mid, t1, page_size, depth + 1)
        return
    if truncated:
        print(f"    warning: more than {OFFSET_CAP} markets closing {t0} to {t1}; kept the first")
    yield from got


def iter_markets(client: CachedClient, end_date_min: str, end_date_max: str, closed: bool = True,
                 page_size: int = 100, tag_id=None) -> Iterator[dict]:
    base = {"closed": str(closed).lower()}
    if tag_id is not None:
        base["tag_id"] = tag_id
    t0 = pd.Timestamp(_iso(end_date_min))
    t1 = pd.Timestamp(_iso(end_date_max))
    yield from _scan_window(client, base, t0, t1, page_size)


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
                  end_date_max: str, closed: bool = True, use_tags: bool = True) -> pd.DataFrame:
    kws = [k.lower() for k in keywords]
    tags = find_tags(client) if use_tags else []
    if tags:
        print(f"  using {len(tags)} topic tags: " + ", ".join(str(t['label']) for t in tags[:12])
              + (" ..." if len(tags) > 12 else ""))
        sources = [t["id"] for t in tags]
    else:
        print("  no topic tags found; scanning all markets by date window (slow)")
        sources = [None]
    rows, seen, scanned, kw_hits = [], set(), 0, 0
    for n, tag_id in enumerate(sources, 1):
        if tag_id is not None:
            print(f"    tag {n}/{len(sources)}")
        for m in iter_markets(client, end_date_min, end_date_max, closed, tag_id=tag_id):
            key = m.get("conditionId") or m.get("id")
            if key in seen:
                continue
            seen.add(key)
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
