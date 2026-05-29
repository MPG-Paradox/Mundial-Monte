"""Team-name normalization.

The historical results feed (martj42) and the schedule feed (openfootball) mostly
agree, but a handful of nations are spelled differently. We canonicalize every
name to the martj42 spelling (the larger dataset). `validate_against` is used at
ingest time to surface any unmapped mismatch instead of silently dropping a team.
"""
from __future__ import annotations

# Canonical form = the spelling used in martj42 results.csv.
# Map every known alias (incl. openfootball spellings) -> canonical.
_ALIASES = {
    "usa": "United States",
    "u.s.a.": "United States",
    "united states of america": "United States",
    "korea republic": "South Korea",
    "republic of korea": "South Korea",
    "korea dpr": "North Korea",
    "ir iran": "Iran",
    "iran (islamic republic of)": "Iran",
    "türkiye": "Turkey",
    "turkiye": "Turkey",
    "cabo verde": "Cape Verde",
    "czechia": "Czech Republic",
    "côte d'ivoire": "Ivory Coast",
    "cote d'ivoire": "Ivory Coast",
    "congo dr": "DR Congo",
    "dr congo": "DR Congo",
    "democratic republic of the congo": "DR Congo",
    "china pr": "China",
    "chinese taipei": "Taiwan",
    "bosnia & herzegovina": "Bosnia and Herzegovina",
    "north macedonia": "North Macedonia",
    "republic of ireland": "Republic of Ireland",
    "curacao": "Curaçao",
}


def normalize_team(name) -> str:
    """Return the canonical team name. NaN/None passes through unchanged."""
    if name is None:
        return name
    s = str(name).strip()
    if not s or s.lower() == "nan":
        return name
    return _ALIASES.get(s.lower(), s)


def validate_against(names, known: set[str]) -> list[str]:
    """Return the subset of `names` (already normalized) that are NOT present in
    the `known` set of historical teams. An empty list means full coverage."""
    return sorted({n for n in names if n not in known})
