"""Smaller unit tests: team normalization, Elo, importance weighting, metrics."""
import numpy as np

from src.features.elo import classify_importance, win_probabilities
from src.models import metrics
from src.teams import normalize_team, validate_against


def test_team_aliases_converge():
    # Both source spellings must map to the same canonical name.
    assert normalize_team("Bosnia & Herzegovina") == normalize_team("Bosnia and Herzegovina")
    assert normalize_team("Korea Republic") == "South Korea"
    assert normalize_team("USA") == "United States"


def test_validate_against():
    assert validate_against(["A", "B"], {"A", "B", "C"}) == []
    assert validate_against(["A", "X"], {"A"}) == ["X"]


def test_importance_ordering():
    assert classify_importance("FIFA World Cup") > classify_importance("Friendly")
    assert classify_importance("FIFA World Cup qualification") > classify_importance("Friendly")


def test_elo_win_probs_sum_to_one():
    for diff in (-400, -100, 0, 100, 400):
        ph, pd_, pa = win_probabilities(diff)
        assert abs(ph + pd_ + pa - 1.0) < 1e-9
    # bigger positive Elo gap -> higher home win prob
    assert win_probabilities(400)[0] > win_probabilities(0)[0]


def test_metrics_perfect_vs_worst():
    y = np.array([2, 1, 0])
    perfect = np.array([[0, 0, 1.0], [0, 1.0, 0], [1.0, 0, 0]])
    assert metrics.log_loss_multi(y, perfect) < 1e-6
    assert metrics.rps(y, perfect) < 1e-9
    assert metrics.accuracy(y, perfect) == 1.0
