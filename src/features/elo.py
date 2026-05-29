"""Rolling Elo rating engine (World-Football-Elo style).

Processes every played international match in chronological order, maintaining a
rating per nation. For each match we record the *pre-match* ratings of both
sides (the only legitimate feature - no leakage), then update after the result.

Formula (eloratings.net):
    E_home = 1 / (1 + 10 ** ((R_away - R_home_adj) / 400))
    R_home_adj = R_home + home_advantage      (0 when neutral)
    K = base_k * importance * G               (G = goal-difference multiplier)
    R' = R + K * (W - E)                      (W: win=1, draw=0.5, loss=0)
"""
from __future__ import annotations

from collections import defaultdict

import pandas as pd

from ..config import load_config


def classify_importance(tournament: str) -> float:
    """Map a tournament label to its Elo importance multiplier."""
    imp = load_config()["elo"]["importance"]
    t = (tournament or "").lower()
    if "fifa world cup" in t and "qualif" not in t:
        return imp["world_cup"]
    if "world cup" in t and "qualif" in t:
        return imp["qualifier"]
    if "qualif" in t:
        return imp["qualifier"]
    if "nations league" in t:
        return imp["nations_league"]
    if "confederations cup" in t:
        return imp["confederations_cup"]
    if any(k in t for k in ("uefa euro", "copa américa", "copa america",
                            "african cup", "afc asian cup", "gold cup",
                            "concacaf championship")):
        return imp["confederation"]
    if "friendly" in t:
        return imp["friendly"]
    return imp["default"]


def _gd_multiplier(goal_diff: int) -> float:
    g = abs(int(goal_diff))
    if g <= 1:
        return 1.0
    if g == 2:
        return 1.5
    return (11.0 + g) / 8.0


def run_elo(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """Annotate `df` with pre-match Elo columns and return (df, final_ratings).

    Added columns: elo_home_pre, elo_away_pre, elo_diff (home - away, including
    home advantage). `df` must be sorted by date ascending.
    """
    cfg = load_config()["elo"]
    base = cfg["base_rating"]
    k_base = cfg["k_factor"]
    home_adv = cfg["home_advantage"]

    ratings: dict[str, float] = defaultdict(lambda: base)
    eh, ea, ediff = [], [], []

    for row in df.itertuples(index=False):
        home, away = row.home_team, row.away_team
        r_home, r_away = ratings[home], ratings[away]
        adv = 0.0 if getattr(row, "neutral", True) else home_adv

        eh.append(r_home)
        ea.append(r_away)
        ediff.append((r_home + adv) - r_away)

        # Only completed matches update the ratings.
        if not getattr(row, "played", False):
            continue
        hs, as_ = row.home_score, row.away_score
        if pd.isna(hs) or pd.isna(as_):
            continue

        exp_home = 1.0 / (1.0 + 10 ** (((r_away) - (r_home + adv)) / 400.0))
        if hs > as_:
            w_home = 1.0
        elif hs < as_:
            w_home = 0.0
        else:
            w_home = 0.5

        k = k_base * classify_importance(row.tournament) * _gd_multiplier(hs - as_)
        delta = k * (w_home - exp_home)
        ratings[home] = r_home + delta
        ratings[away] = r_away - delta

    out = df.copy()
    out["elo_home_pre"] = eh
    out["elo_away_pre"] = ea
    out["elo_diff"] = ediff
    return out, dict(ratings)


def win_probabilities(elo_diff: float) -> tuple[float, float, float]:
    """Elo-only P(home win), P(draw), P(away win) baseline.

    Draw probability follows the common empirical approximation that draws peak
    when teams are evenly matched (Hvattum & Arntzen).
    """
    p_home_excl_draw = 1.0 / (1.0 + 10 ** (-elo_diff / 400.0))
    # Draw share shrinks as the gap widens.
    import math
    p_draw = 0.30 * math.exp(-((elo_diff / 400.0) ** 2) / 2.0)
    p_home = p_home_excl_draw * (1 - p_draw)
    p_away = (1 - p_home_excl_draw) * (1 - p_draw)
    return p_home, p_draw, p_away
