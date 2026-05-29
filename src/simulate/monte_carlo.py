"""Monte-Carlo tournament simulator (vectorized over simulations).

Strategy for speed (N = 50,000 sims):
  * Group matches have fixed pairings -> pre-sample N exact scorelines per fixture
    from the model's Dixon-Coles matrix (exact scores feed GD/GF tiebreakers).
  * Knockout matches only need a winner -> precompute a 48x48 P(i beats j) matrix
    (including penalty-shootout resolution of draws) and index into it.
  * Group standings, best-third selection, slot assignment and every knockout
    round are computed as numpy array ops across all sims at once.

Already-played 2026 matches are pinned to their real results, so re-running each
game week shifts the probabilities as reality replaces simulation.

Output: per-team probability of reaching each round and of winning the Cup.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import load_config
from ..features.build_features import (FEATURE_COLS, match_feature_row,
                                       team_states)
from ..ingest import fetch_history
from ..ingest.fetch_schedule import parse_slot
from ..models import scoreline
from ..models.ensemble import MatchModel
from . import bracket

REACH_ROUNDS = ["Round of 32", "Round of 16", "Quarter-final",
                "Semi-final", "Final", "Champion"]


class TournamentSimulator:
    def __init__(self, model: MatchModel, schedule: dict, history: pd.DataFrame):
        self.model = model
        self.schedule = schedule
        self.history = history
        cfg = load_config()
        self.host = set(cfg["tournament"]["host_nations"])
        self.importance = cfg["elo"]["importance"]["world_cup"]
        self.pen_scale = cfg["simulation"]["penalty_elo_scale"]
        self.max_goals = cfg["model"]["max_goals"]

        self.teams = [t for g in schedule["groups"].values() for t in g]
        self.idx = {t: i for i, t in enumerate(self.teams)}
        self.states = team_states(history)
        self.elo = np.array([self.states.get(t, {}).get("elo", 1500.0) for t in self.teams])
        self.third_table = bracket.precompute_third_assignments(schedule)
        self._played = self._played_results()

    # ---------- precomputation ----------
    def _played_results(self) -> dict:
        """(home, away) -> (home_goals, away_goals) for completed 2026 group games."""
        wc = fetch_history.wc2026_fixtures(self.history)
        out = {}
        for r in wc.itertuples(index=False):
            if r.played and pd.notna(r.home_score) and pd.notna(r.away_score):
                out[(r.home_team, r.away_team)] = (int(r.home_score), int(r.away_score))
        return out

    def _feature_frame(self, pairs, neutral=True) -> pd.DataFrame:
        rows = [match_feature_row(h, a, self.states, host_nations=self.host,
                                  importance=self.importance, neutral=neutral)
                for h, a in pairs]
        return pd.DataFrame(rows)[FEATURE_COLS]

    def _build_pwin(self) -> np.ndarray:
        """48x48 P(team i beats team j) in a neutral knockout (draws -> penalties)."""
        n = len(self.teams)
        pairs = [(self.teams[i], self.teams[j]) for i in range(n) for j in range(n)]
        X = self._feature_frame(pairs, neutral=True)
        proba = self.model.predict_proba(X)          # [away, draw, home]
        p_home = proba[:, 2].reshape(n, n)
        p_draw = proba[:, 1].reshape(n, n)
        # Penalty win prob for the home side from the Elo gap.
        elo_i = self.elo.reshape(n, 1)
        elo_j = self.elo.reshape(1, n)
        pen = 1.0 / (1.0 + 10 ** ((elo_j - elo_i) / self.pen_scale))
        pwin = p_home + p_draw * pen
        np.fill_diagonal(pwin, 0.5)
        return pwin

    # ---------- group stage ----------
    def _simulate_groups(self, n_sims, rng):
        """Return group_first/second/third (dict letter -> (N,) global idx) and
        third stats arrays for best-third ranking."""
        n = self.max_goals + 1
        # Pre-sample every group fixture.
        fixtures = self.schedule["group_fixtures"]
        # Build matrices for all fixtures in one batch.
        pairs = [(f["team1"], f["team2"]) for f in fixtures]
        X = self._feature_frame(pairs, neutral=True)
        lam_h, lam_a = self.model.predict_lambdas(X)
        proba = self.model.predict_proba(X)

        sampled = {}  # fixture index -> (hg[N], ag[N])
        for k, f in enumerate(fixtures):
            key = (f["team1"], f["team2"])
            if key in self._played:
                hg, ag = self._played[key]
                sampled[k] = (np.full(n_sims, hg), np.full(n_sims, ag))
                continue
            mat = scoreline.score_matrix(lam_h[k], lam_a[k], self.model.rho, self.max_goals)
            mat = scoreline.adjust_to_outcome(
                mat, (proba[k, 2], proba[k, 1], proba[k, 0]))
            flat = (mat / mat.sum()).ravel()
            picks = rng.choice(flat.size, size=n_sims, p=flat)
            sampled[k] = (picks // n, picks % n)

        first, second, third = {}, {}, {}
        third_stats = {}  # letter -> (pts(N), gd(N), gf(N))
        for letter, members in self.schedule["groups"].items():
            local = {t: i for i, t in enumerate(members)}
            pts = np.zeros((n_sims, 4)); gd = np.zeros((n_sims, 4)); gf = np.zeros((n_sims, 4))
            for k, f in enumerate(fixtures):
                if f["group"] != letter:
                    continue
                hi, ai = local[f["team1"]], local[f["team2"]]
                hg, ag = sampled[k]
                home_win = hg > ag; away_win = ag > hg; draw = hg == ag
                pts[:, hi] += 3 * home_win + 1 * draw
                pts[:, ai] += 3 * away_win + 1 * draw
                gd[:, hi] += hg - ag; gd[:, ai] += ag - hg
                gf[:, hi] += hg; gf[:, ai] += ag
            # Rank: points -> GD -> GF -> random lots.
            key = (pts * 1e6 + gd * 1e3 + gf * 1e1
                   + rng.random((n_sims, 4)))
            order = np.argsort(-key, axis=1)          # (N,4) local indices, best first
            gmap = np.array([self.idx[t] for t in members])
            first[letter] = gmap[order[:, 0]]
            second[letter] = gmap[order[:, 1]]
            third[letter] = gmap[order[:, 2]]
            rows = np.arange(n_sims)
            third_stats[letter] = (pts[rows, order[:, 2]], gd[rows, order[:, 2]],
                                   gf[rows, order[:, 2]])
        return first, second, third, third_stats

    def _assign_thirds(self, third, third_stats, n_sims, rng):
        """Assign best-8 thirds to their Round-of-32 slots. Returns
        {(match,side): (N,) global idx}."""
        letters = bracket.GROUP_LETTERS
        pts = np.stack([third_stats[l][0] for l in letters], axis=1)   # (N,12)
        gd = np.stack([third_stats[l][1] for l in letters], axis=1)
        gf = np.stack([third_stats[l][2] for l in letters], axis=1)
        key = pts * 1e6 + gd * 1e3 + gf * 1e1 + rng.random((n_sims, 12))
        order = np.argsort(-key, axis=1)                # (N,12) group indices, best first
        top8 = order[:, :8]

        mask = np.zeros(n_sims, dtype=np.int64)
        for k in range(8):
            mask |= (np.int64(1) << top8[:, k].astype(np.int64))

        slots = bracket.third_slots(self.schedule)
        out = {(s["match"], s["side"]): np.full(n_sims, -1, dtype=np.int64) for s in slots}
        for m in np.unique(mask):
            sims = np.where(mask == m)[0]
            qual_letters = frozenset(letters[b] for b in range(12) if (m >> b) & 1)
            assign = self.third_table[qual_letters]
            for (num, side), letter in assign.items():
                out[(num, side)][sims] = third[letter][sims]
        return out

    # ---------- knockout ----------
    def simulate(self, n_sims=None, seed=None):
        cfg = load_config()["simulation"]
        n_sims = n_sims or cfg["n_sims"]
        rng = np.random.default_rng(seed if seed is not None else cfg["seed"])

        pwin = self._build_pwin()
        first, second, third, third_stats = self._simulate_groups(n_sims, rng)
        slot_third = self._assign_thirds(third, third_stats, n_sims, rng)

        reached = {r: np.zeros(len(self.teams)) for r in REACH_ROUNDS}
        winner_of: dict[int, np.ndarray] = {}

        def resolve(slot, num, side):
            info = parse_slot(slot)
            if info["type"] == "group_rank":
                src = first if info["rank"] == 1 else second
                return src[info["group"]]
            if info["type"] == "best_third":
                return slot_third[(num, side)]
            if info["type"] == "winner":
                return winner_of[info["match"]]
            raise ValueError(slot)

        for m in bracket.knockout_order(self.schedule):
            if m["round"] == "Match for third place":
                continue
            home = resolve(m["slot1"], m["num"], "slot1")
            away = resolve(m["slot2"], m["num"], "slot2")
            # Both participants have reached this round.
            np.add.at(reached[m["round"]], home, 1)
            np.add.at(reached[m["round"]], away, 1)
            p = pwin[home, away]
            home_wins = rng.random(n_sims) < p
            w = np.where(home_wins, home, away)
            winner_of[m["num"]] = w
            if m["round"] == "Final":
                np.add.at(reached["Champion"], w, 1)

        # Assemble results table.
        rows = []
        group_of = {t: g for g, members in self.schedule["groups"].items() for t in members}
        for t, i in self.idx.items():
            row = {"team": t, "group": group_of[t], "elo": round(float(self.elo[i]), 1)}
            for r in REACH_ROUNDS:
                row[r] = reached[r][i] / n_sims
            rows.append(row)
        df = pd.DataFrame(rows).sort_values("Champion", ascending=False).reset_index(drop=True)
        return df


def run(n_sims=None, seed=None, model=None, schedule=None, history=None) -> pd.DataFrame:
    """Convenience entry point used by the pipeline."""
    from ..ingest.fetch_schedule import fetch as fetch_schedule
    model = model or MatchModel.load()
    schedule = schedule or fetch_schedule()
    history = history if history is not None else fetch_history.fetch()
    sim = TournamentSimulator(model, schedule, history)
    return sim.simulate(n_sims=n_sims, seed=seed)


if __name__ == "__main__":  # pragma: no cover - manual smoke check
    import time
    t = time.time()
    res = run(n_sims=20000)
    print(f"Simulated in {time.time()-t:.1f}s")
    print(res.head(15).to_string(index=False))
