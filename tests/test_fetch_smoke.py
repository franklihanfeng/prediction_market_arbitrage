"""Runs the live `fetch` command end to end against a fake HTTP client."""

import argparse

import pandas as pd

from pmarb import cli


class FakeClient:
    def __init__(self, load):
        self.load = load

    def get(self, url, params=None):
        if url.endswith("/markets") and "kalshi" in url:
            return self.load("kalshi_markets.json")
        if url.endswith("/tags"):
            return [{"id": 7, "slug": "fed-rates", "label": "Fed Rates"}] if not params["offset"] else []
        if "gamma-api" in url:
            return self.load("polymarket_markets.json") if params["offset"] == 0 else []
        if "/candlesticks" in url:
            return self.load("kalshi_candles_cents.json")
        if "prices-history" in url:
            return self.load("polymarket_history.json")
        raise AssertionError(url)


def test_fetch_pipeline(tmp_path, monkeypatch, load):
    monkeypatch.setattr(cli, "CachedClient", lambda *a, **k: FakeClient(load))
    monkeypatch.setattr(cli, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(cli, "MANUAL", tmp_path / "none.csv")
    monkeypatch.setattr(cli.MATCH, "kalshi_series", ["KXFEDDECISION"])
    args = argparse.Namespace(start="2025-01-01", end="2026-01-01", lookback_days=30,
                              kalshi_status="settled")
    cli.cmd_fetch(args)
    matches = pd.read_csv(tmp_path / "matches.csv")
    assert list(zip(matches.kalshi_id, matches.poly_id)) == [("KXFEDDECISION-25DEC-C25", "0xabc")]
    quotes = pd.read_csv(tmp_path / "quotes.csv.gz")
    assert set(quotes.venue) == {"kalshi", "polymarket"}
