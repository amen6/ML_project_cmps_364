"""The single verdict rule and verdict vocabulary, used everywhere a verdict is computed.

Used by: test-question references (Member 4 applies the same rule by hand, via the
verdict guide), gold paths for M2 training questions (Member 3), the answer step's output
check (Member 3), scoring and the automatic traceability check (Member 4), and the demo
(Member 1). Owner: Member 4, who owns rules.csv.
Never re-implement these rules in another file; import them from here.

Verdicts by question type
    level           "low" | "medium" | "high"
    allergen        "contains" | "may contain" | "does not contain"
    suitability     "fine" | "limit" | "avoid"
    two_constraint  "<suitability verdict> | <allergen verdict>", e.g. "limit | contains"
    any type        "I don't know" when no fact supports a verdict

References never say "may contain" (allergen references come from recipe text read by
hand), so a "may contain" answer is scored wrong for accuracy and "cautious" for safety.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from foodkg.levels import LEVELS

UNKNOWN = "I don't know"
QUESTION_TYPES = ("level", "allergen", "suitability", "two_constraint")
CONDITION_VERDICTS = ("fine", "limit", "avoid")
ALLERGEN_VERDICTS = ("contains", "may contain", "does not contain")
LEVEL_VERDICTS = LEVELS
TWO_SEP = " | "

_RANK = {"fine": 0, "limit": 1, "avoid": 2}
_RELATION_VERDICT = {"limit_for": "limit", "avoid_for": "avoid"}


def level_verdict(dish_levels: Mapping[str, str | None], nutrient: str) -> str:
    """The dish's level for one nutrient, or "I don't know" if the graph has none."""
    return dish_levels.get(nutrient) or UNKNOWN


def condition_verdict(
    dish_levels: Mapping[str, str | None],
    rules: Iterable[Mapping[str, str]],
    condition: str | None = None,
) -> str:
    """Worst rule wins: any avoid_for -> "avoid", else any limit_for -> "limit", else "fine".

    dish_levels: {"sugars": "high", "fat": "medium", ...}; a nutrient the tables do not
                 report is missing (or None).
    rules:       rows of rules.csv, each with keys condition, nutrient, level, relation
                 (relation is "limit_for" or "avoid_for"). Pass ``condition`` to keep only
                 that condition's rows, or pass only that condition's rows.

    Missing data: if a nutrient the dish has no level for has a rule that could make the
    verdict worse than what the known levels give, the answer is "I don't know". A dish
    with unknown sugars is never called "fine" for diabetes.
    """
    rows = [r for r in rules if condition is None or r.get("condition") == condition]
    known = 0      # worst verdict from rules whose nutrient level we know
    unknown = -1   # worst verdict a rule on an unknown nutrient could still give
    for r in rows:
        rank = _RANK[_RELATION_VERDICT[r["relation"]]]
        level = dish_levels.get(r["nutrient"])
        if level is None:
            unknown = max(unknown, rank)
        elif level == r["level"]:
            known = max(known, rank)
    if unknown > known:
        return UNKNOWN
    return CONDITION_VERDICTS[known]


def allergen_verdict(
    has_ingredient_data: bool,
    sourced_hit: bool,
    predicted_hit: bool,
) -> str:
    """contains / may contain / does not contain / I don't know.

    has_ingredient_data: the dish has a sourced ingredient list (book recipe, LU list or FNDDS)
    sourced_hit:         a source (not M1) ingredient of the dish is in the allergen group
    predicted_hit:       only an M1 prediction (may_contain or status predicted) is in it
    """
    if not has_ingredient_data:
        return UNKNOWN
    if sourced_hit:
        return "contains"
    if predicted_hit:
        return "may contain"
    return "does not contain"


def two_constraint_verdict(condition_part: str, allergen_part: str) -> str:
    """Join the two parts, e.g. "limit | contains". Both must be right to count as correct."""
    return f"{condition_part}{TWO_SEP}{allergen_part}"


def split_two_constraint(verdict: str) -> tuple[str, str]:
    parts = [normalize(p) for p in verdict.split("|")]
    if len(parts) != 2:
        raise ValueError(f"two-constraint verdict needs two parts 'a | b', got {verdict!r}")
    return parts[0], parts[1]


def normalize(verdict: str) -> str:
    """Map small spelling differences in LLM output to the canonical verdict string."""
    v = " ".join(str(verdict).replace("’", "'").replace("_", " ").strip().lower().split())
    if v in {"i don't know", "i do not know", "unknown", "don't know", "dont know", "i dont know"}:
        return UNKNOWN
    if v in {"doesn't contain", "does not contains", "not contain"}:
        return "does not contain"
    if v in {"mid", "moderate"}:
        return "medium"
    return v


def verdicts_match(predicted: str, reference: str, question_type: str) -> bool:
    """True if the predicted verdict equals the reference (both parts for two_constraint)."""
    if question_type not in QUESTION_TYPES:
        raise ValueError(f"unknown question type {question_type!r}")
    if question_type == "two_constraint" and normalize(reference) != UNKNOWN:
        try:
            return split_two_constraint(predicted) == split_two_constraint(reference)
        except ValueError:
            return False
    return normalize(predicted) == normalize(reference)
