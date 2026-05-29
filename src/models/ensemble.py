"""The match-prediction ensemble.

Three learners are combined:
  1. LightGBM multiclass classifier          -> W/D/L probabilities
  2. Multinomial logistic regression          -> W/D/L (calibrated linear anchor)
  3. LightGBM Poisson regressors (x2)          -> expected goals -> Dixon-Coles
                                                  scoreline matrix -> W/D/L

Their W/D/L estimates are blended, then isotonic-calibrated. For simulation we
return a Dixon-Coles score matrix rescaled so its margins match the calibrated
W/D/L (scoreline.adjust_to_outcome) - giving exact-score sampling that stays
consistent with the calibrated outcome probabilities.

Class convention everywhere: 0 = away win, 1 = draw, 2 = home win.
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..config import load_config, models_dir
from . import scoreline
from .calibrate import MulticlassCalibrator

ARTIFACT = "match_model.joblib"


class MatchModel:
    def __init__(self, w_clf: float = 0.25, w_score: float = 0.25,
                 w_elo: float = 0.50, rho: float = -0.05):
        # Outcome blend weights over the three W/D/L estimates (classifier,
        # Dixon-Coles scoreline, analytic Elo). The Elo term regularizes toward
        # the strong baseline that is hard to beat on small tournament samples.
        self.w_clf = w_clf
        self.w_score = w_score
        self.w_elo = w_elo
        self.rho = rho
        self.feature_cols: list[str] = []
        self.active_cols: list[str] = []
        self.lgbm_clf: LGBMClassifier | None = None
        self.logit: Pipeline | None = None
        self.reg_home: LGBMRegressor | None = None
        self.reg_away: LGBMRegressor | None = None
        self.calibrator: MulticlassCalibrator | None = None
        self.max_goals = load_config()["model"]["max_goals"]

    # ---------- fitting ----------
    def fit(self, X: pd.DataFrame, y_result, y_home, y_away,
            feature_cols: list[str], seed: int = 42) -> "MatchModel":
        self.feature_cols = list(feature_cols)
        # Drop features that are entirely missing (e.g. odds when none supplied).
        self.active_cols = [c for c in self.feature_cols if X[c].notna().any()]
        Xa = X[self.active_cols]

        self.lgbm_clf = LGBMClassifier(
            n_estimators=400, learning_rate=0.03, num_leaves=31,
            subsample=0.8, colsample_bytree=0.8, min_child_samples=50,
            random_state=seed, verbose=-1,
        ).fit(Xa, y_result)

        self.logit = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, C=1.0)),
        ]).fit(Xa, y_result)

        reg_params = dict(objective="poisson", n_estimators=400, learning_rate=0.03,
                          num_leaves=31, subsample=0.8, colsample_bytree=0.8,
                          min_child_samples=50, random_state=seed, verbose=-1)
        self.reg_home = LGBMRegressor(**reg_params).fit(Xa, y_home)
        self.reg_away = LGBMRegressor(**reg_params).fit(Xa, y_away)
        return self

    def fit_calibration(self, X: pd.DataFrame, y_result, method: str = "isotonic"):
        probs = self._blended_probs(X)
        self.calibrator = MulticlassCalibrator(method=method).fit(probs, np.asarray(y_result))
        return self

    # ---------- prediction ----------
    def _ordered_proba(self, model, Xa) -> np.ndarray:
        """Return probabilities as columns [away(0), draw(1), home(2)] regardless
        of the order the estimator learned its classes in."""
        p = model.predict_proba(Xa)
        order = [list(model.classes_).index(c) for c in (0, 1, 2)]
        return p[:, order]

    def predict_lambdas(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        Xa = X[self.active_cols]
        lam_h = np.clip(self.reg_home.predict(Xa), 0.05, 8.0)
        lam_a = np.clip(self.reg_away.predict(Xa), 0.05, 8.0)
        return lam_h, lam_a

    def _scoreline_probs(self, X: pd.DataFrame) -> np.ndarray:
        lam_h, lam_a = self.predict_lambdas(X)
        out = np.zeros((len(X), 3))
        for i, (lh, la) in enumerate(zip(lam_h, lam_a)):
            mat = scoreline.score_matrix(lh, la, self.rho, self.max_goals)
            ph, pd_, pa = scoreline.outcome_probs(mat)
            out[i] = [pa, pd_, ph]   # [away, draw, home]
        return out

    def _elo_probs(self, X: pd.DataFrame) -> np.ndarray:
        from .baselines import elo_only_probs
        return elo_only_probs(X["elo_diff"].to_numpy())

    def _blended_probs(self, X: pd.DataFrame) -> np.ndarray:
        Xa = X[self.active_cols]
        clf_blend = 0.5 * self._ordered_proba(self.lgbm_clf, Xa) \
            + 0.5 * self._ordered_proba(self.logit, Xa)
        score = self._scoreline_probs(X)
        elo = self._elo_probs(X)
        out = self.w_clf * clf_blend + self.w_score * score + self.w_elo * elo
        return out / out.sum(axis=1, keepdims=True)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Calibrated [away, draw, home] probabilities."""
        probs = self._blended_probs(X)
        if self.calibrator is not None:
            probs = self.calibrator.transform(probs)
        return probs

    def predict_matrix(self, x_row: pd.DataFrame) -> np.ndarray:
        """Dixon-Coles score matrix for a single match, rescaled to the
        calibrated W/D/L margins. x_row is a 1-row DataFrame."""
        lam_h, lam_a = self.predict_lambdas(x_row)
        mat = scoreline.score_matrix(lam_h[0], lam_a[0], self.rho, self.max_goals)
        proba = self.predict_proba(x_row)[0]      # [away, draw, home]
        target = (proba[2], proba[1], proba[0])   # (home, draw, away) for adjust
        return scoreline.adjust_to_outcome(mat, target)

    # ---------- persistence ----------
    def save(self, path=None):
        path = path or (models_dir() / ARTIFACT)
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path=None) -> "MatchModel":
        path = path or (models_dir() / ARTIFACT)
        return joblib.load(path)
