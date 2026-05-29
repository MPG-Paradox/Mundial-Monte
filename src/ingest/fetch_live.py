"""Weekly live update.

The martj42 results feed already contains the 2026 fixtures and fills in scores
as matches are played, so a "live update" is primarily a forced re-download of
results.csv. Bookmaker odds (an optional model feature) are fetched best-effort
from the free BALLDONTLIE FIFA API; any failure degrades gracefully to no odds.
"""
from __future__ import annotations

import pandas as pd

from ..config import env, load_config
from ..io_utils import get_json
from . import fetch_history


def refresh_results() -> pd.DataFrame:
    """Force a fresh download of the historical+2026 results feed."""
    return fetch_history.fetch(force=True)


def fetch_odds() -> dict:
    """Best-effort: map of (home, away) -> implied win/draw/loss probabilities
    from BALLDONTLIE. Returns {} if the API is unavailable or unkeyed.

    The free tier shape can change; we defensively parse and never raise.
    """
    cfg = load_config()["sources"]
    key = env("BALLDONTLIE_API_KEY")
    headers = {"Authorization": key} if key else None
    try:
        data = get_json(f"{cfg['balldontlie_base']}/odds", headers=headers)
    except Exception:
        return {}

    out: dict = {}
    for row in data.get("data", []) if isinstance(data, dict) else []:
        try:
            home = row["home_team"]["name"]
            away = row["away_team"]["name"]
            # Decimal odds -> implied probabilities (then de-vig by normalizing).
            o_h, o_d, o_a = row["home_odds"], row["draw_odds"], row["away_odds"]
            inv = [1.0 / o_h, 1.0 / o_d, 1.0 / o_a]
            s = sum(inv)
            out[(home, away)] = {"p_home": inv[0] / s, "p_draw": inv[1] / s,
                                 "p_away": inv[2] / s}
        except (KeyError, TypeError, ZeroDivisionError):
            continue
    return out


if __name__ == "__main__":  # pragma: no cover - manual smoke check
    df = refresh_results()
    wc = fetch_history.wc2026_fixtures(df)
    print(f"Refreshed. 2026 WC: {wc['played'].sum()}/{len(wc)} matches played.")
    odds = fetch_odds()
    print(f"Odds rows fetched: {len(odds)}")
