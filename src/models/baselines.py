"""Simple baselines the ML ensemble must beat to justify its complexity.

  * elo_only: W/D/L purely from the pre-match Elo difference.
  * market:   W/D/L from de-vigged bookmaker odds (only when odds are present).

Outputs are [away(0), draw(1), home(2)] to match the ensemble.
"""
from __future__ import annotations

import numpy as np

from ..features.elo import win_probabilities


def elo_only_probs(elo_diff) -> np.ndarray:
    elo_diff = np.asarray(elo_diff, dtype=float)
    out = np.zeros((len(elo_diff), 3))
    for i, d in enumerate(elo_diff):
        p_home, p_draw, p_away = win_probabilities(d)
        out[i] = [p_away, p_draw, p_home]
    return out


def market_probs(df) -> np.ndarray | None:
    """[away, draw, home] from market columns, or None if unavailable."""
    cols = ["mkt_p_away", "mkt_p_draw", "mkt_p_home"]
    if not all(c in df.columns for c in cols) or df[cols].isna().all().any():
        return None
    p = df[cols].to_numpy(dtype=float)
    return p / p.sum(axis=1, keepdims=True)
