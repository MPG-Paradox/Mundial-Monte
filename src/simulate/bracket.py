"""Static 2026 bracket structure helpers.

The 2026 format: 12 groups of 4 -> top 2 of each group (24) + the 8 best
third-placed teams advance to a Round of 32, then straight knockout to the Final.

The hard part is assigning the 8 qualifying third-placed teams to their Round-of-32
slots. Each third-slot accepts a third from one of a fixed set of groups
(e.g. '3A/B/C/D/F'). Which third goes where depends on *which* 8 groups produced a
qualifying third - FIFA publishes a 495-row lookup table for this. We reproduce it
algorithmically by solving the constrained bipartite matching for every one of the
C(12,8)=495 combinations once, up front.
"""
from __future__ import annotations

import itertools

from scipy.optimize import linear_sum_assignment

from ..ingest.fetch_schedule import parse_slot

GROUP_LETTERS = list("ABCDEFGHIJKL")


def third_slots(schedule: dict) -> list[dict]:
    """The Round-of-32 slots that receive a best-third team, with allowed groups.
    Returns [{"match": num, "side": "slot1"/"slot2", "groups": [..]}, ...]."""
    out = []
    for m in schedule["knockout"]:
        if m["round"] != "Round of 32":
            continue
        for side in ("slot1", "slot2"):
            info = parse_slot(m[side])
            if info["type"] == "best_third":
                out.append({"match": m["num"], "side": side, "groups": info["groups"]})
    return out


def precompute_third_assignments(schedule: dict) -> dict[frozenset, dict]:
    """Map every possible set of 8 qualifying-third groups -> {(match,side): group}.

    Solved as a perfect bipartite matching (slots <-> groups) constrained so each
    third only fills a slot whose allowed-group set contains it.
    """
    slots = third_slots(schedule)
    n = len(slots)  # 8
    table: dict[frozenset, dict] = {}
    for combo in itertools.combinations(GROUP_LETTERS, n):
        combo_set = set(combo)
        # cost[i][j] = 0 if group combo[j] is allowed in slot i else big.
        cost = [[0 if combo[j] in slots[i]["groups"] else 1_000 for j in range(n)]
                for i in range(n)]
        rows, cols = linear_sum_assignment(cost)
        if any(cost[r][c] >= 1_000 for r, c in zip(rows, cols)):
            continue  # no valid assignment for this combo (shouldn't happen)
        assign = {}
        for r, c in zip(rows, cols):
            slot = slots[r]
            assign[(slot["match"], slot["side"])] = combo[c]
        table[frozenset(combo_set)] = assign
    return table


def knockout_order(schedule: dict) -> list[dict]:
    """Knockout matches sorted by match number (resolution order). Matches with no
    number (the third-place play-off) sort last."""
    return sorted(schedule["knockout"], key=lambda m: (m["num"] is None, m["num"] or 0))


# Round labels in advancement order, used for reporting how far a team got.
ROUND_SEQUENCE = ["Round of 32", "Round of 16", "Quarter-final",
                  "Semi-final", "Final", "Champion"]
