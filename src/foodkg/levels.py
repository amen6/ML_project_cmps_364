"""Nutrient levels: grams per 100 g -> "low", "medium" or "high".

These are the UK front-of-pack traffic-light criteria for FOODS (not drinks), per 100 g, from
the Department of Health / FSA "Guide to creating a front of pack nutrition label" (2016).
Every label in the project goes through this one function, whatever its source (Lebanese
University measurements, the AUB book, our recipe calculator, USDA FNDDS), so all labels mean
the same thing.

    Nutrient        Low            Medium              High
    fat             <= 3.0 g       > 3.0 to 17.5 g     > 17.5 g
    saturated fat   <= 1.5 g       > 1.5 to 5.0 g      > 5.0 g
    sugars          <= 5.0 g       > 5.0 to 22.5 g     > 22.5 g
    salt            <= 0.3 g       > 0.3 to 1.5 g      > 1.5 g

Tables give sodium, not salt: salt = sodium x 2.5 (sodium in mg: salt g = mg x 2.5 / 1000).
Use the sodium column even when a table also prints salt: the LU salt column is rounded down
to one decimal (docs/DECISIONS.md, D5).

Owner: Member 1. Used by: graph building and calculator labels (Member 1), FNDDS labels
(Member 2), text RAG passages (Member 1 writes them, Member 4 indexes them), test references
(Members 4 and 2).
"""

from __future__ import annotations

import math

NUTRIENTS = ("fat", "saturated_fat", "sugars", "salt")
LEVELS = ("low", "medium", "high")

# (low upper bound, high lower bound) in grams per 100 g:
# value <= low -> "low"; value > high -> "high"; otherwise "medium".
CUTOFFS = {
    "fat": (3.0, 17.5),
    "saturated_fat": (1.5, 5.0),
    "sugars": (5.0, 22.5),
    "salt": (0.3, 1.5),
}

SALT_PER_SODIUM = 2.5


def sodium_to_salt(sodium_g: float) -> float:
    """Salt in grams from sodium in grams (salt = sodium x 2.5)."""
    return sodium_g * SALT_PER_SODIUM


def sodium_mg_to_salt_g(sodium_mg: float | None) -> float | None:
    """Salt in grams from sodium in milligrams, the unit every table we use prints.

    None (not reported) stays None, so it can never turn into a fake "low".
    """
    if sodium_mg is None or (isinstance(sodium_mg, float) and math.isnan(sodium_mg)):
        return None
    return sodium_mg * SALT_PER_SODIUM / 1000.0


def level_of(nutrient: str, grams_per_100g: float | None) -> str | None:
    """Level for a value per 100 g. Returns None when the value is missing.

    A missing value means "the table does not report it": that dish gets NO level for that
    nutrient (no edge, no label), and no test question asks about it. Never guess a level.
    """
    if nutrient not in CUTOFFS:
        raise ValueError(f"unknown nutrient {nutrient!r}; expected one of {NUTRIENTS}")
    if grams_per_100g is None or (isinstance(grams_per_100g, float) and math.isnan(grams_per_100g)):
        return None
    if grams_per_100g < 0:
        raise ValueError(f"negative amount for {nutrient}: {grams_per_100g}")
    low, high = CUTOFFS[nutrient]
    if grams_per_100g <= low:
        return "low"
    if grams_per_100g > high:
        return "high"
    return "medium"


def cutoff_sentences() -> list[str]:
    """One sentence per nutrient, for text RAG passages, so that system also knows the cutoffs."""
    out = []
    for n, (low, high) in CUTOFFS.items():
        name = n.replace("_", " ")
        out.append(
            f"Per 100 g, {name} is low at {low} g or less, high above {high} g, "
            f"and medium in between."
        )
    return out
