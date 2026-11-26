"""Recipe calculator: per-100 g values of a cooked dish from its recipe in grams.

Used for two things (docs/DATA_CONTRACTS.md, ``calc_values``):

1. **Training labels** for the 71 AUB-book training dishes: saturated fat, sugars and salt.
   The book prints only fat among our four nutrients, and fat stays the book's own value.
2. **The "USDA calculator" baseline** on the 20 test dishes that also have a book recipe.

Plain-language version: add up what every ingredient brings (grams x value per 100 g), then
divide by the weight of the cooked dish. Cooking boils water off (or, for rice, soaks it up),
so the cooked dish does not weigh what the raw ingredients weighed. The book prints each
cooked dish's water per 100 g. Everything that is not water ("dry matter") stays in the pot:

    cooked weight = dry matter / (1 - cooked water % / 100)

Example: 300 g of raw ingredients holding 210 g of water have 90 g of dry matter. The book says
the dish is 60% water, so the cooked dish weighs 90 / 0.40 = 225 g, and every nutrient is
300 / 225 = 1.33 times more concentrated than in the raw mix.

Missing values: USDA leaves some values empty (most often sugars). If the ingredients without
a value make up more than ``MAX_MISSING_SHARE`` (5%) of the raw weight, that nutrient gets no
value (None, so no label). Below 5%, the missing ones count as 0.

Owner: Member 1 (script 03b_calc_values.py). Tests: tests/test_calc.py.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from foodkg.levels import SALT_PER_SODIUM

MAX_MISSING_SHARE = 0.05
# Per-100 g values the calculator returns (sodium in mg, the rest in g). Water is used only to
# find the cooked weight.
CALC_NUTRIENTS = ("fat", "saturated_fat", "sugars", "sodium_mg")
FAT_CHECK_ABS_G = 2.0
FAT_CHECK_REL = 0.25


@dataclass(frozen=True)
class Line:
    """One recipe line: grams of either a USDA food (``ndb``) or another recipe (``sub_recipe``).

    Book example: "500 g Basic stuffing" in Stuffed squash -> Line(500, sub_recipe="61").
    """

    grams: float
    ndb: int | None = None
    sub_recipe: str | None = None

    def __post_init__(self) -> None:
        if (self.ndb is None) == (self.sub_recipe is None):
            raise ValueError("a recipe line names exactly one of ndb or sub_recipe")
        if not self.grams > 0:
            raise ValueError(f"grams must be positive, got {self.grams!r}")


def expand(
    recipe: str, recipes: Mapping[str, Sequence[Line]], _stack: tuple[str, ...] = ()
) -> dict[int, float]:
    """Raw grams of every USDA food in a recipe, with sub-recipes replaced by their ingredients.

    A line "500 g basic stuffing" takes 500 g of the stuffing's raw mix, split in the same
    proportions as the stuffing recipe. FNDDS foods that list another FNDDS food as an
    ingredient expand the same way (script 02 only needs the keys). Raises ValueError on a
    loop and KeyError on an unknown sub-recipe.
    """
    if recipe in _stack:
        raise ValueError(f"recipe loop: {' -> '.join(_stack + (recipe,))}")
    if recipe not in recipes:
        raise KeyError(f"unknown recipe {recipe!r}")
    out: dict[int, float] = {}
    for line in recipes[recipe]:
        if line.ndb is not None:
            out[line.ndb] = out.get(line.ndb, 0.0) + line.grams
            continue
        sub = expand(line.sub_recipe, recipes, _stack + (recipe,))
        total = sum(sub.values())
        for ndb, grams in sub.items():
            out[ndb] = out.get(ndb, 0.0) + line.grams * grams / total
    return out


def _value(food: Mapping[str, float | None], nutrient: str) -> float | None:
    v = food.get(nutrient)
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return float(v)


def per_100g(
    grams_by_ndb: Mapping[int, float],
    foods: Mapping[int, Mapping[str, float | None]],
    cooked_water: float | None = None,
    max_missing_share: float = MAX_MISSING_SHARE,
) -> dict[str, float | None]:
    """Per-100 g values of the cooked dish.

    grams_by_ndb   raw grams per USDA food, e.g. from ``expand``
    foods          per-100 g values per NDB number (columns of usda_foods.csv: fat,
                   saturated_fat, sugars, sodium_mg, water); None or NaN = not reported
    cooked_water   the book's water (g per 100 g) for the cooked dish; None = no correction
                   (the raw weight is used as the cooked weight)

    Returns fat, saturated_fat, sugars, sodium_mg, salt (g, = sodium x 2.5) per 100 g, plus
    raw_g and cooked_g. A nutrient is None when ingredients lacking it pass the missing share;
    everything is None when the cooked weight cannot be found (water missing).
    """
    raw = float(sum(grams_by_ndb.values()))
    if raw <= 0:
        raise ValueError("a recipe needs a positive total weight")
    unknown = sorted(ndb for ndb in grams_by_ndb if ndb not in foods)
    if unknown:
        raise KeyError(f"no USDA values for NDB numbers {unknown}")

    def total(nutrient: str) -> float | None:
        missing = sum(g for ndb, g in grams_by_ndb.items() if _value(foods[ndb], nutrient) is None)
        if missing / raw > max_missing_share:
            return None
        return sum(
            g * _value(foods[ndb], nutrient) / 100.0
            for ndb, g in grams_by_ndb.items()
            if _value(foods[ndb], nutrient) is not None
        )

    cooked: float | None = raw
    if cooked_water is not None:
        if not 0 <= cooked_water < 100:
            raise ValueError(f"cooked water must be in [0, 100) g per 100 g, got {cooked_water}")
        water = total("water")
        if water is None:
            cooked = None
        else:
            dry = raw - water
            if dry <= 0:
                raise ValueError("the raw ingredients have no dry matter; check the recipe grams")
            cooked = dry / (1.0 - cooked_water / 100.0)

    out: dict[str, float | None] = {}
    for nutrient in CALC_NUTRIENTS:
        t = total(nutrient)
        out[nutrient] = None if (t is None or cooked is None) else t / cooked * 100.0
    sodium = out["sodium_mg"]
    out["salt"] = None if sodium is None else sodium * SALT_PER_SODIUM / 1000.0
    out["raw_g"] = raw
    out["cooked_g"] = cooked
    return out


def fat_check(calculated: float | None, book: float | None) -> bool | None:
    """True if our calculated fat agrees with the book's printed fat (within 2 g or 25%).

    The book computed its values from the same recipe, so a big gap usually means a wrong USDA
    link or a typing error in the recipe. The dish then goes to a person, who fixes the link in
    calc_link_overrides.csv or writes down why the book differs. None if a value is missing.
    """
    if calculated is None or book is None:
        return None
    return abs(calculated - book) <= max(FAT_CHECK_ABS_G, FAT_CHECK_REL * book)
