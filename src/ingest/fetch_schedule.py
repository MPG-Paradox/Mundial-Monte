"""Ingest the 2026 World Cup structure from openfootball/worldcup.json.

Produces the data the simulator needs:
  * groups: {"A": [4 teams], ... "L": [...]}            (12 groups)
  * group_fixtures: 72 group-stage matches with group labels
  * knockout: 32 matches with slot placeholders, e.g.
        {"num":73,"round":"Round of 32","slot1":"2A","slot2":"2B"}
        {"num":89,"round":"Round of 16","slot1":"W73","slot2":"W74"} ...
    Slot grammar: '1A'=winner group A, '2A'=runner-up, '3A/B/C/D/F'=a best-third
    placed team from one of those groups, 'W73'=winner of match 73.
"""
from __future__ import annotations

import re

from ..config import load_config
from ..io_utils import load_json
from ..teams import normalize_team

_KO_ROUNDS = {
    "Round of 32",
    "Round of 16",
    "Quarter-final",
    "Semi-final",
    "Match for third place",
    "Final",
}


def fetch(force: bool = False) -> dict:
    cfg = load_config()["sources"]
    doc = load_json(cfg["schedule_2026"], "worldcup_2026.json", force=force)
    matches = doc["matches"]

    groups: dict[str, list[str]] = {}
    group_fixtures: list[dict] = []
    knockout: list[dict] = []

    # ---- group stage ----
    group_num = 0
    for m in matches:
        grp = m.get("group")
        if grp and grp.startswith("Group"):
            letter = grp.split()[-1]
            t1, t2 = normalize_team(m["team1"]), normalize_team(m["team2"])
            groups.setdefault(letter, [])
            for t in (t1, t2):
                if t not in groups[letter]:
                    groups[letter].append(t)
            group_num += 1
            group_fixtures.append(
                {
                    "num": group_num,
                    "group": letter,
                    "date": m.get("date"),
                    "team1": t1,
                    "team2": t2,
                    "ground": m.get("ground"),
                }
            )

    # ---- knockout ----
    for m in matches:
        if m.get("round") in _KO_ROUNDS:
            knockout.append(
                {
                    "num": m.get("num"),
                    "round": m["round"],
                    "date": m.get("date"),
                    "slot1": m["team1"],
                    "slot2": m["team2"],
                    "ground": m.get("ground"),
                }
            )
    knockout.sort(key=lambda x: (x["num"] is None, x["num"]))

    return {
        "groups": {k: groups[k] for k in sorted(groups)},
        "group_fixtures": group_fixtures,
        "knockout": knockout,
    }


def all_teams(schedule: dict | None = None) -> list[str]:
    """Flat list of the 48 participating nations."""
    if schedule is None:
        schedule = fetch()
    teams = [t for grp in schedule["groups"].values() for t in grp]
    return sorted(teams)


def parse_slot(slot: str) -> dict:
    """Classify a knockout slot placeholder.

    Returns one of:
      {"type":"group_rank","rank":1|2,"group":"A"}
      {"type":"best_third","groups":["A","B","C","D","F"]}
      {"type":"winner","match":73}
    """
    s = slot.strip()
    if re.fullmatch(r"[12][A-L]", s):
        return {"type": "group_rank", "rank": int(s[0]), "group": s[1]}
    if s.startswith("3") and "/" in s:
        return {"type": "best_third", "groups": s[1:].split("/")}
    if re.fullmatch(r"W\d+", s):
        return {"type": "winner", "match": int(s[1:])}
    raise ValueError(f"Unrecognized knockout slot: {slot!r}")


if __name__ == "__main__":  # pragma: no cover - manual smoke check
    sch = fetch()
    print("Groups:")
    for k, v in sch["groups"].items():
        print(f"  {k}: {v}")
    print(f"{len(sch['group_fixtures'])} group fixtures, "
          f"{len(sch['knockout'])} knockout matches.")
    print("Sample R32 slots:",
          [(m['num'], m['slot1'], m['slot2']) for m in sch['knockout'][:4]])
