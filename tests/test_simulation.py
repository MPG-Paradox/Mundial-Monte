"""End-to-end simulation invariants (needs cached data + a trained model)."""
import pytest

from src.config import models_dir
from src.ingest import fetch_history
from src.ingest.fetch_schedule import fetch as fetch_schedule

pytestmark = pytest.mark.skipif(
    not (models_dir() / "match_model.joblib").exists(),
    reason="trained model not found - run `python -m src.models.train` first",
)


@pytest.fixture(scope="module")
def result():
    from src.models.ensemble import MatchModel
    from src.simulate.monte_carlo import TournamentSimulator
    sim = TournamentSimulator(MatchModel.load(), fetch_schedule(), fetch_history.fetch())
    return sim.simulate(n_sims=3000, seed=7)


def test_all_48_teams(result):
    assert len(result) == 48


def test_probability_conservation(result):
    assert abs(result["Champion"].sum() - 1.0) < 1e-6
    assert abs(result["Final"].sum() - 2.0) < 1e-6
    assert abs(result["Semi-final"].sum() - 4.0) < 1e-6
    assert abs(result["Round of 32"].sum() - 32.0) < 1e-6


def test_rounds_monotonic(result):
    cols = ["Round of 32", "Round of 16", "Quarter-final",
            "Semi-final", "Final", "Champion"]
    for i in range(len(cols) - 1):
        assert (result[cols[i]] >= result[cols[i + 1]] - 1e-9).all()


def test_probabilities_in_unit_interval(result):
    cols = ["Round of 32", "Round of 16", "Quarter-final",
            "Semi-final", "Final", "Champion"]
    assert (result[cols] >= 0).all().all()
    assert (result[cols] <= 1).all().all()
