"""Ingest historical international results (martj42/international_results).

results.csv contains every international match since 1872 AND the already-drawn
2026 World Cup fixtures (with NA scores that fill in as matches are played), so
this single source powers both training and the weekly live update.

Columns: date, home_team, away_team, home_score, away_score, tournament, city,
country, neutral.
"""
from __future__ import annotations

import pandas as pd

from ..config import load_config
from ..io_utils import download_to
from ..teams import normalize_team


def fetch(force: bool = False) -> pd.DataFrame:
    """Download (cached) results.csv + shootouts.csv and return a tidy frame.

    Returns columns:
      date (datetime), home_team, away_team, home_score, away_score (nullable
      int), tournament, city, country, neutral (bool), played (bool),
      so_winner (penalty-shootout winner team or NA).
    """
    cfg = load_config()["sources"]
    res_path = download_to(cfg["history_results"], "results.csv", force=force)
    sho_path = download_to(cfg["history_shootouts"], "shootouts.csv", force=force)

    df = pd.read_csv(res_path)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["neutral"] = df["neutral"].astype(str).str.upper().eq("TRUE")

    for col in ("home_score", "away_score"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    df["played"] = df["home_score"].notna() & df["away_score"].notna()

    df["home_team"] = df["home_team"].map(normalize_team)
    df["away_team"] = df["away_team"].map(normalize_team)

    # Attach penalty-shootout winners (for knockout history; group games ignore it).
    sho = pd.read_csv(sho_path)
    sho["date"] = pd.to_datetime(sho["date"], errors="coerce")
    sho["home_team"] = sho["home_team"].map(normalize_team)
    sho["away_team"] = sho["away_team"].map(normalize_team)
    sho["winner"] = sho["winner"].map(normalize_team)
    sho = sho[["date", "home_team", "away_team", "winner"]].rename(
        columns={"winner": "so_winner"}
    )
    df = df.merge(sho, on=["date", "home_team", "away_team"], how="left")

    return df.sort_values("date").reset_index(drop=True)


def wc2026_fixtures(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Subset of the frame that is the 2026 World Cup (group-stage fixtures with
    real team names; knockout fixtures are not in results.csv until drawn)."""
    if df is None:
        df = fetch()
    year = load_config()["tournament"]["year"]
    mask = (df["tournament"] == "FIFA World Cup") & (df["date"].dt.year == year)
    return df[mask].reset_index(drop=True)


if __name__ == "__main__":  # pragma: no cover - manual smoke check
    data = fetch()
    print(f"Loaded {len(data):,} matches, {data['date'].dt.year.max()} latest.")
    wc = wc2026_fixtures(data)
    print(f"2026 World Cup rows: {len(wc)} ({wc['played'].sum()} played).")
