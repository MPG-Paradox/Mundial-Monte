"""2026 bracket structure: slot parsing and third-place assignment table."""
import pytest

from src.ingest.fetch_schedule import fetch, parse_slot
from src.simulate import bracket


@pytest.fixture(scope="module")
def schedule():
    return fetch()


def test_twelve_groups_of_four(schedule):
    assert len(schedule["groups"]) == 12
    assert all(len(v) == 4 for v in schedule["groups"].values())
    assert len(schedule["group_fixtures"]) == 72
    assert len(schedule["knockout"]) == 32


def test_parse_slot_variants():
    assert parse_slot("1A") == {"type": "group_rank", "rank": 1, "group": "A"}
    assert parse_slot("2L") == {"type": "group_rank", "rank": 2, "group": "L"}
    assert parse_slot("W101") == {"type": "winner", "match": 101}
    assert parse_slot("3A/B/C/D/F")["type"] == "best_third"
    assert set(parse_slot("3A/B/C/D/F")["groups"]) == set("ABCDF")


def test_eight_third_slots(schedule):
    slots = bracket.third_slots(schedule)
    assert len(slots) == 8


def test_third_assignment_table_complete_and_valid(schedule):
    table = bracket.precompute_third_assignments(schedule)
    assert len(table) == 495  # C(12, 8)
    slots = {(s["match"], s["side"]): set(s["groups"]) for s in bracket.third_slots(schedule)}
    for combo, assign in table.items():
        # bijective: 8 distinct groups, each from the combo
        assert len(assign) == 8
        assert set(assign.values()) == set(combo)
        # each assigned group is allowed in its slot
        for slot_key, letter in assign.items():
            assert letter in slots[slot_key]


def test_knockout_order_sorted(schedule):
    order = bracket.knockout_order(schedule)
    nums = [m["num"] for m in order if m["num"] is not None]
    assert nums == sorted(nums)
