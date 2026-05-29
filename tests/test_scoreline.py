"""Dixon-Coles scoreline model: probabilities and outcome maths."""
import numpy as np

from src.models import scoreline


def test_matrix_sums_to_one():
    mat = scoreline.score_matrix(1.6, 1.1, rho=-0.05, max_goals=10)
    assert abs(mat.sum() - 1.0) < 1e-9


def test_outcome_probs_sum_to_one():
    mat = scoreline.score_matrix(2.0, 0.8)
    ph, pd_, pa = scoreline.outcome_probs(mat)
    assert abs(ph + pd_ + pa - 1.0) < 1e-9
    assert ph > pa  # stronger attack should win more often


def test_adjust_to_outcome_hits_target():
    mat = scoreline.score_matrix(1.3, 1.3)
    target = (0.55, 0.25, 0.20)  # (home, draw, away)
    adj = scoreline.adjust_to_outcome(mat, target)
    ph, pd_, pa = scoreline.outcome_probs(adj)
    assert abs(ph - 0.55) < 1e-6
    assert abs(pd_ - 0.25) < 1e-6
    assert abs(pa - 0.20) < 1e-6


def test_expected_goals_tracks_lambda():
    eh, ea = scoreline.expected_goals(scoreline.score_matrix(2.1, 0.9))
    assert abs(eh - 2.1) < 0.1
    assert abs(ea - 0.9) < 0.1


def test_sample_scores_in_range():
    rng = np.random.default_rng(0)
    mat = scoreline.score_matrix(1.5, 1.2, max_goals=8)
    s = scoreline.sample_scores(mat, rng, size=1000)
    assert s.shape == (1000, 2)
    assert s.min() >= 0 and s.max() <= 8
