import pandas as pd

from pmarb import kalshi, polymarket
from pmarb.http import CachedClient


def test_kalshi_candles_cents(load):
    rows = kalshi.parse_candles("T", load("kalshi_candles_cents.json")["candlesticks"])
    assert rows[0]["yes_bid"] == 0.41 and rows[0]["yes_ask"] == 0.43 and rows[0]["price"] == 0.42
    assert rows[1]["price"] is None and rows[1]["yes_bid"] == 0.0
    assert rows[0]["ts"] == pd.Timestamp(1764000000, unit="s", tz="UTC")


def test_kalshi_candles_dollars(load):
    rows = kalshi.parse_candles("T", load("kalshi_candles_dollars.json")["candlesticks"])
    assert (rows[0]["yes_bid"], rows[0]["yes_ask"]) == (0.41, 0.43)


def test_kalshi_market(load):
    m = kalshi.parse_market(load("kalshi_markets.json")["markets"][0], "KXFEDDECISION")
    assert m["question"] == "Fed decision in Dec 2025? — Cut 25bps"
    assert m["result"] == "yes" and m["series"] == "KXFEDDECISION"


def test_polymarket_markets(load):
    rows = [polymarket.parse_market(m) for m in load("polymarket_markets.json")]
    assert rows[1] is None  # non YES/NO market skipped
    m = rows[0]
    assert m["market_id"] == "0xabc" and m["yes_token"] == "111" and m["result"] == "yes"


def test_polymarket_history(load):
    rows = polymarket.parse_history("0xabc", load("polymarket_history.json")["history"])
    assert [r["price"] for r in rows] == [0.55, 0.57]


def test_cache_offline(tmp_path, monkeypatch, load):
    c = CachedClient(tmp_path, min_interval=0)
    monkeypatch.setattr(c, "_fetch", lambda url, params: load("polymarket_history.json"))
    first = c.get("https://clob.polymarket.com/prices-history", {"market": "1"})
    off = CachedClient(tmp_path, offline=True)
    assert off.get("https://clob.polymarket.com/prices-history", {"market": "1"}) == first


def test_kalshi_falls_back_to_historical(monkeypatch, load):
    calls = []

    class Fake:
        def get(self, url, params=None):
            calls.append(url)
            return None if "/series/" in url else load("kalshi_candles_cents.json")

    df = kalshi.fetch_candles(Fake(), "KXFED", "T", 1763990000, 1764010000, "1h")
    assert any("/historical/" in u for u in calls) and len(df) == 2


def test_polymarket_paginates_past_short_pages():
    pages = {0: [{"id": i} for i in range(3)], 100: [{"id": 9}], 200: []}

    class Fake:
        def get(self, url, params=None):
            assert params["end_date_min"].endswith("Z")
            return pages[params["offset"]]

    got = list(polymarket.iter_markets(Fake(), "2025-01-01", "2025-12-31"))
    assert [m["id"] for m in got] == [0, 1, 2, 9]


def _http_422():
    import requests
    r = requests.Response()
    r.status_code = 422
    return requests.HTTPError("422", response=r)


def test_polymarket_splits_window_on_offset_cap():
    """A window with more markets than the offset cap is split in half until each fits."""
    markets = [{"id": i, "end": pd.Timestamp("2025-01-01", tz="UTC") + pd.Timedelta(hours=i)}
               for i in range(300)]

    class Fake:
        def get(self, url, params=None):
            lo, hi = pd.Timestamp(params["end_date_min"]), pd.Timestamp(params["end_date_max"])
            inside = [m for m in markets if lo <= m["end"] < hi]
            if params["offset"] >= 100:  # pretend the cap is 100 for the test
                raise _http_422()
            return inside[params["offset"]:params["offset"] + params["limit"]]

    old = polymarket.OFFSET_CAP
    polymarket.OFFSET_CAP = 100
    try:
        got = list(polymarket.iter_markets(Fake(), "2025-01-01", "2025-01-14", page_size=50))
    finally:
        polymarket.OFFSET_CAP = old
    assert sorted(m["id"] for m in got) == list(range(300))


def test_find_tags_filters_by_keyword():
    class Fake:
        def get(self, url, params=None):
            if params["offset"]:
                return []
            return [{"id": 1, "slug": "fed-rates", "label": "Fed Rates"},
                    {"id": 2, "slug": "nba", "label": "NBA"},
                    {"id": 3, "slug": "inflation", "label": "Inflation"}]

    assert [t["id"] for t in polymarket.find_tags(Fake())] == [1, 3]
