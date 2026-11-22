"""Nutrient level cutoffs per 100 g (UK front-of-pack criteria for foods).

Check these against the UK guidance linked in the P12 description before relying on them.
Owner: Member 1. Used by graph building (1), M1 labels (2), and the text RAG passages (3).
"""

NUTRIENTS = ("fat", "saturated_fat", "sugars", "salt")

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
    return sodium_g * SALT_PER_SODIUM


def level_of(nutrient: str, grams_per_100g: float) -> str:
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
