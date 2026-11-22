"""The single verdict rule, used everywhere a verdict is computed.

Used by: gold paths for M2 training questions (Member 3), the automatic traceability
check (Member 4), and the demo (Member 1). Owner: Member 4, who owns rules.csv.
Never re-implement these rules in another file; import them from here.
"""

from collections.abc import Iterable


def condition_verdict(dish_levels: dict[str, str], rules: Iterable[dict]) -> str:
    """Worst rule wins: any avoid_for -> "avoid", else any limit_for -> "limit", else "fine".

    dish_levels: {"sugars": "high", ...}
    rules: rows of rules.csv for ONE condition, each with keys nutrient, level, relation
           (relation is "limit_for" or "avoid_for").
    """
    verdict = "fine"
    for r in rules:
        if dish_levels.get(r["nutrient"]) != r["level"]:
            continue
        if r["relation"] == "avoid_for":
            return "avoid"
        if r["relation"] == "limit_for":
            verdict = "limit"
    return verdict


def allergen_verdict(
    has_ingredient_data: bool,
    sourced_hit: bool,
    predicted_hit: bool,
) -> str:
    """contains / may contain / does not contain / I don't know."""
    if not has_ingredient_data:
        return "I don't know"
    if sourced_hit:
        return "contains"
    if predicted_hit:
        return "may contain"
    return "does not contain"
