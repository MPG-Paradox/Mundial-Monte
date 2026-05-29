"""Tiny HTTP download helpers with on-disk caching.

Free data sources rate-limit, so every fetch is cached under data/raw and we
only re-download when explicitly asked (force=True) or the cache is missing.
"""
from __future__ import annotations

import json
from pathlib import Path

import requests

from .config import raw_dir

DEFAULT_TIMEOUT = 30
HEADERS = {"User-Agent": "wc2026-predictor/1.0 (+https://localhost)"}


def download_to(url: str, filename: str, *, force: bool = False) -> Path:
    """Download `url` to data/raw/`filename`, returning the local path.

    Uses the cached copy unless force=True or the file is absent."""
    dest = raw_dir() / filename
    if dest.exists() and not force:
        return dest
    resp = requests.get(url, headers=HEADERS, timeout=DEFAULT_TIMEOUT)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    return dest


def load_json(url: str, filename: str, *, force: bool = False) -> dict:
    """Download (cached) and parse a JSON document."""
    path = download_to(url, filename, force=force)
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def get_json(url: str, *, headers: dict | None = None, params: dict | None = None) -> dict:
    """Direct (uncached) JSON GET, used for live API calls."""
    h = dict(HEADERS)
    if headers:
        h.update(headers)
    resp = requests.get(url, headers=h, params=params, timeout=DEFAULT_TIMEOUT)
    resp.raise_for_status()
    return resp.json()
