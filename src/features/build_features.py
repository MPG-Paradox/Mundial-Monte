"""Match-level feature engineering for the ML ensemble.

All features use ONLY pre-match information (no leakage):
  * Elo: elo_home_pre, elo_away_pre, elo_diff            (from elo.run_elo)
  * Rolling, recency-weighted form per side: goals for/against, points-per-game
  * Rest days since each team's previous match
  * Context: neutral venue, host-nation advantage, tournament importance
  * Optional market-implied probabilities (when odds are supplied)

Targets (present only for played matches):
  result (0=away win, 1=draw, 2=home win), home_goals, away_goals.
"""
from __future__ import annotations

from collections import defaultdict, deque

import numpy as np
import pandas as pd

from ..config import load_config
from .elo import classify_importance, run_elo

FEATURE_COLS = [
    "elo_diff", "elo_home_pre", "elo_away_pre",
    "form_ppg_home", "form_gf_home", "form_ga_home",
    "form_ppg_away", "form_gf_away", "form_ga_away",
    "form_ppg_diff", "form_gf_diff", "form_ga_diff",
    "rest_home", "rest_away", "rest_diff",
    "neutral", "host_home", "host_away", "importance",
    "mkt_p_home", "mkt_p_draw", "mkt_p_away",
]


def _weighted_form(history: deque, halflife: float) -> tuple[float, float, float]:
    """Recency-weighted (points-per-game, goals-for, goals-against) from a team's
    recent matches. history holds (points, gf, ga) most-recent-last."""
    if not history:
        return np.nan, np.nan, np.nan
    items = list(history)
    n = len(items)
    # age 0 = most recent; weight = 0.5 ** (age / halflife)
    weights = [0.5 ** ((n - 1 - i) / halflife) for i in range(n)]
    wsum = sum(weights)
    ppg = sum(w * it[0] for w, it in zip(weights, items)) / wsum
    gf = sum(w * it[1] for w, it in zip(weights, items)) / wsum
    ga = sum(w * it[2] for w, it in zip(weights, items)) / wsum
    return ppg, gf, ga


def build_features(df: pd.DataFrame, odds: dict | None = None) -> pd.DataFrame:
    """Return a feature/target table aligned 1:1 with the input matches.

    `df` is the tidy results frame (sorted by date). `odds` optionally maps
    (home, away) -> {p_home, p_draw, p_away}.
    """
    fcfg = load_config()["features"]
    window = fcfg["form_window"]
    halflife = fcfg["form_halflife"]
    odds = odds or {}

    df = df.sort_values("date").reset_index(drop=True)
    df, _ = run_elo(df)

    hist: dict[str, deque] = defaultdict(lambda: deque(maxlen=window))
    last_date: dict[str, pd.Timestamp] = {}

    rows = []
    for r in df.itertuples(index=False):
        home, away = r.home_team, r.away_team
        ppg_h, gf_h, ga_h = _weighted_form(hist[home], halflife)
        ppg_a, gf_a, ga_a = _weighted_form(hist[away], halflife)

        rest_h = (r.date - last_date[home]).days if home in last_date else np.nan
        rest_a = (r.date - last_date[away]).days if away in last_date else np.nan
        # Cap absurd rest gaps (e.g. first appearance in decades).
        rest_h = min(rest_h, 365) if pd.notna(rest_h) else np.nan
        rest_a = min(rest_a, 365) if pd.notna(rest_a) else np.nan

        country = getattr(r, "country", None)
        mkt = odds.get((home, away), {})

        feat = {
            "date": r.date, "home_team": home, "away_team": away,
            "tournament": r.tournament, "played": r.played,
            "elo_diff": r.elo_diff, "elo_home_pre": r.elo_home_pre,
            "elo_away_pre": r.elo_away_pre,
            "form_ppg_home": ppg_h, "form_gf_home": gf_h, "form_ga_home": ga_h,
            "form_ppg_away": ppg_a, "form_gf_away": gf_a, "form_ga_away": ga_a,
            "form_ppg_diff": _sub(ppg_h, ppg_a), "form_gf_diff": _sub(gf_h, gf_a),
            "form_ga_diff": _sub(ga_h, ga_a),
            "rest_home": rest_h, "rest_away": rest_a, "rest_diff": _sub(rest_h, rest_a),
            "neutral": int(bool(getattr(r, "neutral", True))),
            "host_home": int(country == home),
            "host_away": int(country == away),
            "importance": classify_importance(r.tournament),
            "mkt_p_home": mkt.get("p_home", np.nan),
            "mkt_p_draw": mkt.get("p_draw", np.nan),
            "mkt_p_away": mkt.get("p_away", np.nan),
        }

        if r.played and pd.notna(r.home_score) and pd.notna(r.away_score):
            hs, as_ = int(r.home_score), int(r.away_score)
            feat["home_goals"] = hs
            feat["away_goals"] = as_
            feat["result"] = 2 if hs > as_ else (0 if hs < as_ else 1)
            # update rolling history AFTER reading features
            hist[home].append((3 if hs > as_ else (1 if hs == as_ else 0), hs, as_))
            hist[away].append((3 if as_ > hs else (1 if hs == as_ else 0), as_, hs))
            last_date[home] = r.date
            last_date[away] = r.date
        else:
            feat["home_goals"] = np.nan
            feat["away_goals"] = np.nan
            feat["result"] = np.nan

        rows.append(feat)

    return pd.DataFrame(rows)


def _sub(a, b):
    if pd.isna(a) or pd.isna(b):
        return np.nan
    return a - b


def team_states(df: pd.DataFrame) -> dict[str, dict]:
    """Snapshot each team's *current* Elo rating and recency-weighted form after
    processing all played matches. Used to build feature rows for hypothetical
    2026 matchups in the simulator.

    Returns {team: {"elo", "ppg", "gf", "ga", "last_date"}}.
    """
    fcfg = load_config()["features"]
    window, halflife = fcfg["form_window"], fcfg["form_halflife"]
    df = df.sort_values("date").reset_index(drop=True)
    df, ratings = run_elo(df)

    hist: dict[str, deque] = defaultdict(lambda: deque(maxlen=window))
    last_date: dict[str, pd.Timestamp] = {}
    for r in df.itertuples(index=False):
        if not (r.played and pd.notna(r.home_score) and pd.notna(r.away_score)):
            continue
        hs, as_ = int(r.home_score), int(r.away_score)
        hist[r.home_team].append((3 if hs > as_ else (1 if hs == as_ else 0), hs, as_))
        hist[r.away_team].append((3 if as_ > hs else (1 if hs == as_ else 0), as_, hs))
        last_date[r.home_team] = r.date
        last_date[r.away_team] = r.date

    states = {}
    for team, rating in ratings.items():
        ppg, gf, ga = _weighted_form(hist[team], halflife)
        states[team] = {"elo": rating, "ppg": ppg, "gf": gf, "ga": ga,
                        "last_date": last_date.get(team)}
    return states


def match_feature_row(home: str, away: str, states: dict, *, host_nations: set,
                      importance: float, neutral: bool = True,
                      rest_days: float = 4.0) -> dict:
    """Build a single FEATURE_COLS feature dict for a hypothetical matchup from
    the current team states (used for 2026 fixtures the model has never seen)."""
    sh = states.get(home, {})
    sa = states.get(away, {})
    elo_h = sh.get("elo", load_config()["elo"]["base_rating"])
    elo_a = sa.get("elo", load_config()["elo"]["base_rating"])
    adv = 0.0 if neutral else load_config()["elo"]["home_advantage"]
    host_h = int(home in host_nations)
    host_a = int(away in host_nations)
    # A host nation playing at home gets the Elo home-advantage nudge.
    eff_adv = adv + (load_config()["elo"]["home_advantage"] if (host_h and not host_a) else 0.0)

    return {
        "elo_diff": (elo_h + eff_adv) - elo_a,
        "elo_home_pre": elo_h, "elo_away_pre": elo_a,
        "form_ppg_home": sh.get("ppg"), "form_gf_home": sh.get("gf"), "form_ga_home": sh.get("ga"),
        "form_ppg_away": sa.get("ppg"), "form_gf_away": sa.get("gf"), "form_ga_away": sa.get("ga"),
        "form_ppg_diff": _sub(sh.get("ppg"), sa.get("ppg")),
        "form_gf_diff": _sub(sh.get("gf"), sa.get("gf")),
        "form_ga_diff": _sub(sh.get("ga"), sa.get("ga")),
        "rest_home": rest_days, "rest_away": rest_days, "rest_diff": 0.0,
        "neutral": int(neutral), "host_home": host_h, "host_away": host_a,
        "importance": importance,
        "mkt_p_home": np.nan, "mkt_p_draw": np.nan, "mkt_p_away": np.nan,
    }


def training_frame(features: pd.DataFrame) -> pd.DataFrame:
    """Rows usable for supervised training: played, recent enough, with form."""
    min_year = load_config()["features"]["min_history_year"]
    mask = (
        features["played"]
        & (features["date"].dt.year >= min_year)
        & features["form_ppg_home"].notna()
        & features["form_ppg_away"].notna()
    )
    return features[mask].reset_index(drop=True)
