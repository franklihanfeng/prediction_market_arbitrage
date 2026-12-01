"""Small HTTP helper: polite rate limiting, retries and an on-disk JSON cache."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import requests

from .config import RAW_DIR

USER_AGENT = "pmarb-research/0.1 (+https://github.com)"


class CachedClient:
    def __init__(self, cache_dir: Path = RAW_DIR, min_interval: float = 0.25,
                 retries: int = 4, timeout: float = 30.0, offline: bool = False):
        self.cache_dir = Path(cache_dir)
        self.min_interval = min_interval
        self.retries = retries
        self.timeout = timeout
        self.offline = offline
        self._last = 0.0
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT

    def _key(self, url: str, params: dict | None) -> Path:
        blob = json.dumps([url, sorted((params or {}).items())], default=str)
        h = hashlib.sha1(blob.encode()).hexdigest()[:16]
        host = url.split("//", 1)[-1].split("/", 1)[0].replace(".", "_")
        return self.cache_dir / host / f"{h}.json"

    def get(self, url: str, params: dict | None = None, use_cache: bool = True) -> Any:
        path = self._key(url, params)
        if use_cache and path.exists():
            return json.loads(path.read_text())
        if self.offline:
            raise FileNotFoundError(f"offline and not cached: {url} {params}")
        data = self._fetch(url, params)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
        return data

    def get_text(self, url: str, params: dict | None = None, use_cache: bool = True) -> str | None:
        """Like get(), for CSV and other non-JSON responses (cached as a JSON string)."""
        path = self._key(url, params).with_suffix(".txt.json")
        if use_cache and path.exists():
            return json.loads(path.read_text())
        if self.offline:
            raise FileNotFoundError(f"offline and not cached: {url} {params}")
        data = self._fetch(url, params, text=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
        return data

    def _fetch(self, url: str, params: dict | None, text: bool = False) -> Any:
        delay = 1.0
        for attempt in range(self.retries + 1):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                r = self.session.get(url, params=params, timeout=self.timeout)
            except requests.RequestException:
                if attempt == self.retries:
                    raise
            else:
                if r.status_code == 404:
                    return None
                if r.status_code not in (429, 500, 502, 503, 504):
                    r.raise_for_status()
                    return r.text if text else r.json()
                if attempt == self.retries:
                    r.raise_for_status()
            time.sleep(delay)
            delay *= 2
        raise RuntimeError("unreachable")
