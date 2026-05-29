"""Scoring metrics for match-outcome probability forecasts.

Probability arrays are ordered [away(0), draw(1), home(2)] to match the model.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-15


def log_loss_multi(y: np.ndarray, probs: np.ndarray) -> float:
    """Multiclass log loss (lower is better)."""
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(probs, dtype=float), EPS, 1.0)
    return float(-np.mean(np.log(p[np.arange(len(y)), y])))


def brier_multi(y: np.ndarray, probs: np.ndarray) -> float:
    """Multiclass Brier score (lower is better)."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(probs, dtype=float)
    onehot = np.zeros_like(p)
    onehot[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((p - onehot) ** 2, axis=1)))


def rps(y: np.ndarray, probs: np.ndarray) -> float:
    """Ranked Probability Score for ordered outcomes (home > draw > away).

    Respects ordinality (predicting a draw when the home team wins is penalised
    less than predicting an away win). Lower is better.
    """
    y = np.asarray(y, dtype=int)
    p = np.asarray(probs, dtype=float)
    # Reorder columns to ordinal [home(2), draw(1), away(0)].
    p_ord = p[:, [2, 1, 0]]
    o_ord = np.zeros_like(p_ord)
    # y: 2=home,1=draw,0=away -> ordinal index 0,1,2
    ord_idx = {2: 0, 1: 1, 0: 2}
    for row, yi in enumerate(y):
        o_ord[row, ord_idx[int(yi)]] = 1.0
    cum_p = np.cumsum(p_ord, axis=1)
    cum_o = np.cumsum(o_ord, axis=1)
    return float(np.mean(np.sum((cum_p - cum_o) ** 2, axis=1) / (p_ord.shape[1] - 1)))


def accuracy(y: np.ndarray, probs: np.ndarray) -> float:
    return float(np.mean(np.asarray(y, dtype=int) == np.argmax(probs, axis=1)))
