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


# ------------------------------------------------- script 03b: the book recipes -> calc_values
#
# The book recipes come from arab_recipes (book lines with grams), their USDA foods from
# usda_links (the line's link, script 03), overridden by data/manual/calc_link_overrides.csv on
# (book_no, line_no) (rule 18: the overrides change only the calculator, never graph edges).
# A line with no printed grams is skipped (its weight is unknown and negligible). A line with
# grams but no USDA food (left unlinked) counts as an ingredient WITHOUT values: the 5% rule
# then decides whether the nutrient can still be computed. Owner: Member 1.

UNLINKED = -1   # stands for every unlinked line: an "ingredient" with no value at all
CALC_VALUES_COLUMNS = (
    "dish_slug", "book_no", "use", "raw_g", "cooked_g", "fat", "saturated_fat", "sugars",
    "sodium_mg", "salt", "fat_book", "fat_check", "n_lines", "missing_note",
)


def _text(df):
    return df.fillna("").astype(str)


def book_links(usda_links, overrides=None) -> dict[tuple[str, int], tuple[int | None, str]]:
    """(book_no, line_no) -> (ndb or None, how) for every linked book line: "override" from
    calc_link_overrides, else "link" (the first linked mention of that line in usda_links)."""
    out: dict[tuple[str, int], tuple[int | None, str]] = {}
    for r in _text(usda_links).to_dict("records"):
        if not r["recipe_id"].startswith("book:"):
            continue
        key = (r["recipe_id"].split(":", 1)[1], int(float(r["line_no"])))
        ndb = r["ndb"].strip()
        if key not in out or (out[key][0] is None and ndb):
            out[key] = (int(float(ndb)) if ndb else None, "link")
    if overrides is not None:
        for r in _text(overrides).to_dict("records"):
            if r["ndb"].strip():
                out[(r["book_no"].strip(), int(float(r["line_no"])))] = (
                    int(float(r["ndb"])), "override")
    return out


def book_recipes(arab_recipes, usda_links, overrides=None
                 ) -> tuple[dict[str, list[Line]], dict[str, list[str]]]:
    """Every book recipe as calc Lines (keys: book numbers as strings) and, per recipe, notes
    about the lines that were skipped (no grams) or left without a USDA food."""
    links = book_links(usda_links, overrides)
    recipes: dict[str, list[Line]] = {}
    notes: dict[str, list[str]] = {}
    for r in _text(arab_recipes).to_dict("records"):
        if r["recipe_source"] != "aub_book":
            continue
        no, line = r["book_no"].strip(), int(float(r["line_no"]))
        recipes.setdefault(no, [])
        note = notes.setdefault(no, [])
        if not r["grams"].strip():
            note.append(f"no grams: line {line} ({r['ingredient_text']})")
            continue
        grams = float(r["grams"])
        sub = r["sub_recipe_book_no"].strip()
        if sub:
            recipes[no].append(Line(grams, sub_recipe=sub))
            continue
        ndb, _ = links.get((no, line), (None, "none"))
        if ndb is None:
            note.append(f"unlinked: line {line} ({r['ingredient_text']}, {grams:g} g)")
            recipes[no].append(Line(grams, ndb=UNLINKED))
        else:
            recipes[no].append(Line(grams, ndb=ndb))
    return recipes, notes


def foods_table(usda_foods) -> dict[int, dict[str, float | None]]:
    """usda_foods as {ndb: {fat, saturated_fat, sugars, sodium_mg, water}} (+ the UNLINKED row)."""
    cols = ("fat", "saturated_fat", "sugars", "sodium_mg", "water")
    out = {UNLINKED: dict.fromkeys(cols)}
    for r in usda_foods.to_dict("records"):
        out[int(r["ndb"])] = {c: _value(r, c) for c in cols}
    return out


def calc_values(arab_recipes, usda_links, overrides, usda_foods, nutrients, book, splits
                ):
    """calc_values (docs/DATA_CONTRACTS.md §4): one row per book recipe with decision train
    (use = label) or test_recipe (use = calculator_only), values per 100 g of the cooked dish.

    nutrients = arab.published() (the book's water and fat), book = arab.book(),
    splits = arab.split(). LEAKAGE (rule 16): a test dish's row is calculator_only, never a label.
    """
    import pandas as pd

    recipes, notes = book_recipes(arab_recipes, usda_links, overrides)
    book_lines = _text(arab_recipes).query("recipe_source == 'aub_book'")
    printed_lines = book_lines["book_no"].str.strip().value_counts().to_dict()
    foods = foods_table(usda_foods)
    aub = {r["dish_slug"]: r for r in nutrients[nutrients["source"] == "aub"].to_dict("records")}
    rows = []
    for b in _text(book).to_dict("records"):
        if b["decision"] not in ("train", "test_recipe"):
            continue
        slug, no = b["dish_slug"], b["book_no"].strip()
        use = "label" if b["decision"] == "train" else "calculator_only"
        if (use == "label") != (slug in splits["train"]):
            raise ValueError(f"book {no} ({slug}): decision {b['decision']} disagrees with split")
        row = {"dish_slug": slug, "book_no": no, "use": use,
               "n_lines": int(printed_lines.get(no, 0))}
        note = list(notes.get(no, []))
        printed = aub.get(slug, {})
        water, fat_book = _value(printed, "water_g_100g"), _value(printed, "fat_g_100g")
        row["fat_book"] = fat_book
        values: dict[str, float | None] = {}
        try:
            grams = expand(no, recipes)
            for ndb in grams:
                if ndb not in foods:
                    note.append(f"NDB {ndb} not in usda_foods")
                    foods[ndb] = dict.fromkeys(foods[UNLINKED])
            values = per_100g(grams, foods, cooked_water=water)
            raw = values["raw_g"]
            for n in CALC_NUTRIENTS:
                if values[n] is None and values["cooked_g"] is not None:
                    share = sum(g for ndb, g in grams.items()
                                if _value(foods[ndb], n) is None) / raw
                    note.append(f"{n} empty: {share:.0%} of the weight has no USDA value")
            if values["cooked_g"] is None:
                note.append("everything empty: no cooked weight (water unknown for >5% of it)")
        except (KeyError, ValueError) as err:
            note.append(f"not computed: {err}")
        for c in ("raw_g", "cooked_g", "fat", "saturated_fat", "sugars", "sodium_mg", "salt"):
            v = values.get(c)
            row[c] = None if v is None else round(float(v), 3)
        row["fat_check"] = fat_check(row["fat"], fat_book)
        row["missing_note"] = "; ".join(note)
        rows.append(row)
    return pd.DataFrame(rows, columns=list(CALC_VALUES_COLUMNS))


def fat_check_report(calc_values, arab_recipes, usda_links, overrides, usda_foods):
    """Every line of every recipe whose fat_check is False (J17): grams, printed text, the USDA
    food used and the fat it brings, so a person can find a wrong link or explain the gap."""
    import pandas as pd

    links = book_links(usda_links, overrides)
    foods = foods_table(usda_foods)
    desc = {int(r["ndb"]): r.get("description", "") for r in usda_foods.to_dict("records")}
    bad = calc_values[calc_values["fat_check"].astype(str) == "False"]
    rows = []
    for c in bad.to_dict("records"):
        for r in _text(arab_recipes).to_dict("records"):
            if r["recipe_source"] != "aub_book" or r["book_no"].strip() != str(c["book_no"]):
                continue
            line = int(float(r["line_no"]))
            ndb, how = links.get((r["book_no"].strip(), line), (None, ""))
            g = float(r["grams"]) if r["grams"].strip() else None
            fat = _value(foods.get(ndb, {}), "fat") if ndb is not None else None
            rows.append({
                "dish_slug": c["dish_slug"], "book_no": c["book_no"], "fat_calc": c["fat"],
                "fat_book": c["fat_book"], "line_no": line, "grams": g,
                "ingredient_text": r["ingredient_text"],
                "sub_recipe_book_no": r["sub_recipe_book_no"],
                "ndb": "" if ndb is None else ndb, "how": how,
                "usda_description": desc.get(ndb, ""), "fat_per_100g": fat,
                "fat_g_brought": None if g is None or fat is None else round(g * fat / 100, 1),
            })
    return pd.DataFrame(rows)
