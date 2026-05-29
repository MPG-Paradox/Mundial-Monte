"""Train the match-prediction ensemble and persist it.

Uses a time-based split: base learners fit on the earlier matches, the
probability calibrator fits on a held-out recent slice (no leakage). The trained
MatchModel is saved to models/match_model.joblib together with metadata.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from ..config import load_config, models_dir
from ..features.build_features import FEATURE_COLS, build_features, training_frame
from ..ingest import fetch_history
from .ensemble import MatchModel


def train_model(features_df=None, calib_fraction: float = 0.15, verbose: bool = True):
    cfg = load_config()["model"]
    if features_df is None:
        features_df = build_features(fetch_history.fetch())
    tr = training_frame(features_df).sort_values("date").reset_index(drop=True)

    cut = int(len(tr) * (1 - calib_fraction))
    train_part, calib_part = tr.iloc[:cut], tr.iloc[cut:]
    if verbose:
        print(f"Training on {len(train_part):,} matches, "
              f"calibrating on {len(calib_part):,} (since {calib_part.date.min().date()}).")

    model = MatchModel(rho=-0.05)
    model.fit(
        train_part, train_part["result"].astype(int),
        train_part["home_goals"].astype(float), train_part["away_goals"].astype(float),
        feature_cols=FEATURE_COLS, seed=cfg["random_state"],
    )
    model.fit_calibration(calib_part, calib_part["result"].astype(int),
                          method=cfg["calibration"])

    if verbose:
        from .metrics import log_loss_multi, rps
        probs = model.predict_proba(calib_part)
        y = calib_part["result"].astype(int).to_numpy()
        print(f"Holdout log-loss={log_loss_multi(y, probs):.4f}  "
              f"RPS={rps(y, probs):.4f}  (active features: {len(model.active_cols)})")
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib-fraction", type=float, default=0.15)
    args = ap.parse_args()
    model = train_model(calib_fraction=args.calib_fraction)
    path = model.save()
    meta = {
        "active_cols": model.active_cols,
        "feature_cols": model.feature_cols,
        "rho": model.rho,
        "weights": {"clf": model.w_clf, "score": model.w_score, "elo": model.w_elo},
    }
    (models_dir() / "model_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved model -> {path}")


if __name__ == "__main__":
    main()
