"""Shared configuration loading and path helpers.

Every module imports `load_config()` so the YAML in config.yaml is the single
source of truth for data URLs, model knobs and simulation settings.
"""
from __future__ import annotations

import functools
import os
from pathlib import Path

import yaml

# Project root = two levels up from this file (src/config.py -> src -> root).
ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config.yaml"


@functools.lru_cache(maxsize=1)
def load_config() -> dict:
    """Load config.yaml once and cache it."""
    with open(CONFIG_PATH, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    return cfg


def resolve_path(relative: str) -> Path:
    """Turn a config-relative path (e.g. 'data/raw') into an absolute Path,
    creating the directory if it does not yet exist."""
    p = ROOT / relative
    p.mkdir(parents=True, exist_ok=True)
    return p


def raw_dir() -> Path:
    return resolve_path(load_config()["paths"]["raw"])


def processed_dir() -> Path:
    return resolve_path(load_config()["paths"]["processed"])


def models_dir() -> Path:
    return resolve_path(load_config()["paths"]["models"])


def env(name: str, default: str | None = None) -> str | None:
    """Read an environment variable (used for optional API keys)."""
    return os.environ.get(name, default)
