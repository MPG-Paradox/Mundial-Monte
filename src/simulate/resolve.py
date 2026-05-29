"""Resolve the *actual* bracket state from real results played so far.

Unlike the Monte-Carlo simulator (which plays out unknown matches many times),
this walks the single real timeline: it computes real group standings once all of
a group's matches are played, fills the Round-of-32 slots, and follows real
knockout winners as far as results allow. Used to know which concrete fixtures
are coming up next for per-match predictions.
"""
from __future__ import annotations

import pandas as pd

from ..ingest.fetch_schedule import parse_slot
from . import bracket


def _group_complete_standings(schedule, played):
    """{letter: [team1st, team2nd, team3rd, team4th]} for fully-played groups."""
    standings = {}
    for letter, members in schedule["groups"].items():
        fixtures = [f for f in schedule["group_fixtures"] if f["group"] == letter]
        if not all((f["team1"], f["team2"]) in played for f in fixtures):
            continue  # group not finished
        tab = {t: {"pts": 0, "gd": 0, "gf": 0} for t in members}
        for f in fixtures:
            hg, ag = played[(f["team1"], f["team2"])]
            h, a = f["team1"], f["team2"]
            if hg > ag:
                tab[h]["pts"] += 3
            elif ag > hg:
                tab[a]["pts"] += 3
            else:
                tab[h]["pts"] += 1; tab[a]["pts"] += 1
            tab[h]["gd"] += hg - ag; tab[a]["gd"] += ag - hg
            tab[h]["gf"] += hg; tab[a]["gf"] += ag
        ordered = sorted(members,
                         key=lambda t: (tab[t]["pts"], tab[t]["gd"], tab[t]["gf"], t),
                         reverse=True)
        standings[letter] = ordered
    return standings


def actual_bracket(schedule: dict, played: dict, shootouts: dict | None = None) -> dict:
    """Return {match_num: {"home","away","played","result"}} for every knockout
    match whose participants are determined by real results. `shootouts` maps
    (home, away) -> winning team for knockout ties decided on penalties."""
    shootouts = shootouts or {}
    standings = _group_complete_standings(schedule, played)
    all_groups_done = len(standings) == 12

    # Best-third assignment for the real outcome (only if every group is done).
    third_assign = {}
    if all_groups_done:
        # Rank thirds by (pts,gd,gf) using the same recompute.
        ranks = []
        for letter in bracket.GROUP_LETTERS:
            fixtures = [f for f in schedule["group_fixtures"] if f["group"] == letter]
            tab = {t: {"pts": 0, "gd": 0, "gf": 0} for t in schedule["groups"][letter]}
            for f in fixtures:
                hg, ag = played[(f["team1"], f["team2"])]
                h, a = f["team1"], f["team2"]
                if hg > ag: tab[h]["pts"] += 3
                elif ag > hg: tab[a]["pts"] += 3
                else: tab[h]["pts"] += 1; tab[a]["pts"] += 1
                tab[h]["gd"] += hg - ag; tab[a]["gd"] += ag - hg
                tab[h]["gf"] += hg; tab[a]["gf"] += ag
            third = standings[letter][2]
            ranks.append((letter, tab[third]["pts"], tab[third]["gd"], tab[third]["gf"]))
        ranks.sort(key=lambda x: (x[1], x[2], x[3]), reverse=True)
        qual = frozenset(r[0] for r in ranks[:8])
        assign = bracket.precompute_third_assignments(schedule)[qual]
        third_assign = assign

    winners: dict[int, str] = {}
    determined: dict[int, dict] = {}

    def resolve_slot(slot, num, side):
        info = parse_slot(slot)
        if info["type"] == "group_rank":
            st = standings.get(info["group"])
            return None if st is None else st[info["rank"] - 1]
        if info["type"] == "best_third":
            letter = third_assign.get((num, side))
            return standings[letter][2] if letter else None
        if info["type"] == "winner":
            return winners.get(info["match"])
        return None

    for m in bracket.knockout_order(schedule):
        if m["round"] == "Match for third place":
            continue
        home = resolve_slot(m["slot1"], m["num"], "slot1")
        away = resolve_slot(m["slot2"], m["num"], "slot2")
        if home is None or away is None:
            continue
        res = played.get((home, away)) or played.get((away, home))
        rec = {"home": home, "away": away, "round": m["round"],
               "date": m.get("date"), "played": res is not None, "result": res}
        determined[m["num"]] = rec
        if res is not None:
            hg, ag = res if (home, away) in played else res[::-1]
            if hg > ag:
                winners[m["num"]] = home
            elif ag > hg:
                winners[m["num"]] = away
            else:  # knockout draw -> decided on penalties
                winners[m["num"]] = (shootouts.get((home, away))
                                     or shootouts.get((away, home)) or home)
    return determined
