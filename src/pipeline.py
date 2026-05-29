"""Weekly pipeline - the single command you run each game week.

  1. Re-download the latest results (2026 scores fill in as matches are played).
  2. Load the trained model; snapshot current team Elo/form.
  3. Monte-Carlo simulate the rest of the tournament -> per-team round & title odds.
  4. Predict every concretely-known upcoming match (W/D/L, expected goals, most
     likely scoreline).
  5. Save a timestamped snapshot (+ latest.json) so the dashboard can show how the
     numbers move week to week.

Usage:  python -m src.pipeline [--sims 50000]
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .config import processed_dir
from .features.build_features import FEATURE_COLS, match_feature_row, team_states
from .ingest import fetch_history, fetch_live
from .ingest.fetch_schedule import fetch as fetch_schedule
from .models import scoreline
from .models.ensemble import MatchModel
from .simulate import resolve
from .simulate.monte_carlo import TournamentSimulator
from .config import load_config


def predict_fixture(model, states, host, importance, home, away, neutral=True) -> dict:
    X = pd.DataFrame([match_feature_row(home, away, states, host_nations=host,
                                        importance=importance, neutral=neutral)])[FEATURE_COLS]
    proba = model.predict_proba(X)[0]          # [away, draw, home]
    mat = model.predict_matrix(X)
    eh, ea = scoreline.expected_goals(mat)
    i, j = np.unravel_index(np.argmax(mat), mat.shape)
    return {
        "home": home, "away": away,
        "p_home": round(float(proba[2]), 4),
        "p_draw": round(float(proba[1]), 4),
        "p_away": round(float(proba[0]), 4),
        "exp_home": round(float(eh), 2), "exp_away": round(float(ea), 2),
        "likely_score": f"{int(i)}-{int(j)}",
        "likely_score_prob": round(float(mat[i, j]), 4),
    }


def _shootout_map(history) -> dict:
    out = {}
    for r in history.itertuples(index=False):
        sw = getattr(r, "so_winner", None)
        if isinstance(sw, str) and sw and sw != "nan":
            out[(r.home_team, r.away_team)] = sw
    return out


def run_pipeline(n_sims=None, refresh=True) -> dict:
    cfg = load_config()
    host = set(cfg["tournament"]["host_nations"])
    importance = cfg["elo"]["importance"]["world_cup"]

    history = fetch_live.refresh_results() if refresh else fetch_history.fetch()
    schedule = fetch_schedule()
    model = MatchModel.load()
    states = team_states(history)

    # --- tournament simulation ---
    sim = TournamentSimulator(model, schedule, history)
    probs = sim.simulate(n_sims=n_sims)

    # --- upcoming match predictions ---
    played = sim._played
    wc = fetch_history.wc2026_fixtures(history)
    n_played = int(wc["played"].sum())

    upcoming = []
    # unplayed group fixtures
    for f in schedule["group_fixtures"]:
        if (f["team1"], f["team2"]) in played:
            continue
        pred = predict_fixture(model, states, host, importance, f["team1"], f["team2"])
        pred.update({"stage": f"Group {f['group']}", "date": f["date"], "num": f["num"]})
        upcoming.append(pred)
    # determined-but-unplayed knockout fixtures
    shootouts = _shootout_map(history)
    determined = resolve.actual_bracket(schedule, played, shootouts)
    for num, rec in determined.items():
        if rec["played"]:
            continue
        pred = predict_fixture(model, states, host, importance, rec["home"], rec["away"])
        pred.update({"stage": rec["round"], "date": rec["date"], "num": num})
        upcoming.append(pred)
    upcoming.sort(key=lambda p: (p["date"] or "", p["num"]))

    stage = "Pre-tournament" if n_played == 0 else (
        "Group stage" if n_played < 72 else "Knockouts")

    snapshot = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "n_sims": int(n_sims or cfg["simulation"]["n_sims"]),
        "matches_played": n_played,
        "total_matches": len(schedule["group_fixtures"]) + len(schedule["knockout"]),
        "stage": stage,
        "probabilities": probs.to_dict(orient="records"),
        "upcoming": upcoming,
    }
    snapshot = _add_movement(snapshot)
    _save(snapshot)
    return snapshot


def _add_movement(snapshot: dict) -> dict:
    """Attach week-over-week change in title probability vs the previous latest."""
    prev_path = processed_dir() / "latest.json"
    if prev_path.exists():
        prev = json.loads(prev_path.read_text())
        prev_champ = {r["team"]: r["Champion"] for r in prev.get("probabilities", [])}
        for r in snapshot["probabilities"]:
            r["champion_delta"] = round(r["Champion"] - prev_champ.get(r["team"], r["Champion"]), 4)
    else:
        for r in snapshot["probabilities"]:
            r["champion_delta"] = 0.0
    return snapshot


def _save(snapshot: dict):
    date = snapshot["generated_at"][:10]
    (processed_dir() / f"snapshot_{date}.json").write_text(json.dumps(snapshot, indent=2))
    (processed_dir() / "latest.json").write_text(json.dumps(snapshot, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=None)
    ap.add_argument("--no-refresh", action="store_true", help="skip re-downloading results")
    args = ap.parse_args()
    snap = run_pipeline(n_sims=args.sims, refresh=not args.no_refresh)
    print(f"[{snap['generated_at']}] stage={snap['stage']} "
          f"played={snap['matches_played']}/{snap['total_matches']} sims={snap['n_sims']:,}")
    top = snap["probabilities"][:8]
    print("\nTitle favourites:")
    for r in top:
        print(f"  {r['team']:<14} {r['Champion']*100:5.1f}%  (reach final {r['Final']*100:4.1f}%)")
    print(f"\n{len(snap['upcoming'])} upcoming fixtures predicted. Next 5:")
    for p in snap["upcoming"][:5]:
        print(f"  {p['date']} {p['stage']:<10} {p['home']} vs {p['away']}: "
              f"H {p['p_home']*100:.0f}% / D {p['p_draw']*100:.0f}% / A {p['p_away']*100:.0f}% "
              f"(~{p['likely_score']})")
    print(f"\nSnapshot saved to {processed_dir() / 'latest.json'}")


if __name__ == "__main__":
    main()
