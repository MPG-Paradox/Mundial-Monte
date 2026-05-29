"""Dixon-Coles bivariate Poisson scoreline model.

Given expected goals for each side (lambda_home, lambda_away) we build a full
score probability matrix P(home=i, away=j). The Dixon-Coles tau correction fixes
the well-known under-prediction of 0-0/1-1/1-0/0-1 by an independent Poisson.

This matrix is the heart of the simulator: we read W/D/L from it, and we sample
exact scorelines from it (needed for group goal-difference tiebreakers).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import poisson


def _tau(i: int, j: int, lh: float, la: float, rho: float) -> float:
    if i == 0 and j == 0:
        return 1.0 - lh * la * rho
    if i == 0 and j == 1:
        return 1.0 + lh * rho
    if i == 1 and j == 0:
        return 1.0 + la * rho
    if i == 1 and j == 1:
        return 1.0 - rho
    return 1.0


def score_matrix(lh: float, la: float, rho: float = -0.05,
                 max_goals: int = 10) -> np.ndarray:
    """Return a (max_goals+1, max_goals+1) matrix of P(home=i, away=j)."""
    lh = max(float(lh), 1e-3)
    la = max(float(la), 1e-3)
    home = poisson.pmf(np.arange(max_goals + 1), lh)
    away = poisson.pmf(np.arange(max_goals + 1), la)
    mat = np.outer(home, away)
    # Apply low-score dependence correction to the 2x2 corner.
    for i in (0, 1):
        for j in (0, 1):
            mat[i, j] *= _tau(i, j, lh, la, rho)
    mat /= mat.sum()
    return mat


def outcome_probs(mat: np.ndarray) -> tuple[float, float, float]:
    """(P(home win), P(draw), P(away win)) from a score matrix."""
    p_home = float(np.tril(mat, -1).sum())   # i > j
    p_draw = float(np.trace(mat))            # i == j
    p_away = float(np.triu(mat, 1).sum())    # i < j
    return p_home, p_draw, p_away


def adjust_to_outcome(mat: np.ndarray, target: tuple[float, float, float]) -> np.ndarray:
    """Rescale the three outcome regions of `mat` so its W/D/L margins match
    `target` (a calibrated outcome estimate), preserving the scoreline *shape*
    within each region. Keeps simulation sampling consistent with the calibrated
    outcome probabilities.
    """
    p_home, p_draw, p_away = outcome_probs(mat)
    th, td, ta = target
    out = mat.copy()
    n = mat.shape[0]
    fh = th / p_home if p_home > 1e-12 else 0.0
    fd = td / p_draw if p_draw > 1e-12 else 0.0
    fa = ta / p_away if p_away > 1e-12 else 0.0
    for i in range(n):
        for j in range(n):
            if i > j:
                out[i, j] *= fh
            elif i == j:
                out[i, j] *= fd
            else:
                out[i, j] *= fa
    s = out.sum()
    return out / s if s > 0 else mat


def sample_scores(mat: np.ndarray, rng: np.random.Generator, size: int = 1):
    """Sample `size` (home_goals, away_goals) pairs from a score matrix."""
    flat = mat.ravel()
    flat = flat / flat.sum()
    n = mat.shape[0]
    idx = rng.choice(flat.size, size=size, p=flat)
    return np.column_stack(np.unravel_index(idx, (n, n)))


def expected_goals(mat: np.ndarray) -> tuple[float, float]:
    n = mat.shape[0]
    goals = np.arange(n)
    return float((mat.sum(axis=1) * goals).sum()), float((mat.sum(axis=0) * goals).sum())
