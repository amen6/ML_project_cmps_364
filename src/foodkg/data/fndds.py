"""USDA FNDDS 2021-2023 as M1's large labeled dish set (script 02): fndds_dishes, fndds_excluded.

Owner: Member 2. Rules: docs/DECISIONS.md D16; docs/LEAKAGE.md rules 10, 15, 19.
Formats: docs/DATA_CONTRACTS.md §4.

    dishes, excluded = build(path("fndds_raw_dir"), usda_foods, aliases, arab_dishes,
                             load_config("m1"))

Real column names in the FDC "survey food" CSV release of 2024-10-31 (checked on the files):
    survey_fndds_food   fdc_id, food_code, wweia_category_number, start_date, end_date
    input_food          id, fdc_id, fdc_of_input_food (always empty), seq_num, amount,
                        sr_code, sr_description, unit, portion_code, portion_description,
                        gram_weight, retention_code
    wweia_food_category wweia_food_category, wweia_food_category_description
    food                fdc_id, data_type, description, food_category_id, publication_date
    food_nutrient       id, fdc_id, nutrient_id, amount, ...
    nutrient            id, name, unit_name, nutrient_nbr, rank

``input_food.sr_code`` holds three kinds of code:
    4-6 digits     an ingredient (NDB number; 6-digit 100xxx / 907xxx codes are ARS-defined)
    999xxx         a single nutrient or nutrient composite ("Vitamin D as ingredient"): dropped
    8 digits       another FNDDS food used "as ingredient": replaced by its own ingredients
An ingredient code without a ``usda_foods`` row is dropped too; both kinds of drop are counted in
``n_dropped_ingredients``.

Beverages (WWEIA category numbers). The playbook's list (1002-1008, 1202-1208, 1402-1404,
7002-7804, 9402-9406) catches 579 foods; with plant-based milk (1902), baby juice and baby water
(9202-9204) and human milk (9602) it catches 605, the count in the FNDDS documentation. Final
list: ``BEVERAGE_RANGES``.

LEAKAGE: ``fndds_dishes`` keeps ingredient ids and the four levels only, never gram weights or
the food's nutrient values (rule 10). Any food whose description contains an English or
transliterated alias of any Arab dish (whole words, any case) is dropped (rule 15).
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path

import pandas as pd

from foodkg import levels
from foodkg.data import usda
from foodkg.data.calc import Line, expand

Log = Callable[[str], None]

TABLES = (
    "food", "survey_fndds_food", "input_food", "food_nutrient", "nutrient", "wweia_food_category",
)
# (first, last) WWEIA category numbers counted as beverages, inclusive.
BEVERAGE_RANGES = (
    (1002, 1008),  # milk
    (1202, 1208),  # flavored milk
    (1402, 1404),  # milk shakes and other dairy drinks
    (1902, 1902),  # plant-based milk
    (7002, 7804),  # juices, soft drinks, coffee, tea, alcohol, water
    (9202, 9204),  # baby juice, baby water
    (9402, 9406),  # infant formulas
    (9602, 9602),  # human milk
)
# sr_code 999000-999999: single nutrients and nutrient composites, not foods.
SINGLE_NUTRIENT_CODES = (999000, 999999)
FOOD_CODE_DIGITS = 8
# our level column -> usda.NUTRIENTS key whose value feeds levels.level_of
LEVEL_SOURCES = {
    "fat_level": "fat",
    "saturated_fat_level": "saturated_fat",
    "sugars_level": "sugars",
    "salt_level": "sodium_mg",
}
LEVEL_COLUMNS = tuple(LEVEL_SOURCES)
DISH_COLUMNS = (
    "food_code", "fdc_id", "description", "wweia_category", "ingredient_ndbs",
    "n_dropped_ingredients", *LEVEL_COLUMNS, "split",
)
EXCLUDED_COLUMNS = ("food_code", "description", "reason", "detail")
REASONS = ("beverage", "arab_dish_match", "few_ingredients")  # checked in this order
SPLITS = ("train", "val", "test")


def _nbr(value) -> str:
    """'204', 204, '204.0' -> '204' (nutrient numbers as text, decimals that matter kept)."""
    s = str(value).strip()
    try:
        f = float(s)
    except ValueError:
        return s
    return str(int(f)) if f.is_integer() else s


def _find(raw_dir: Path, name: str) -> Path:
    try:
        return next(Path(raw_dir).rglob(f"{name}.csv"))
    except StopIteration:
        raise FileNotFoundError(f"{name}.csv not found under {raw_dir}") from None


def read_tables(raw_dir: Path, log: Log = print) -> dict[str, pd.DataFrame]:
    """The six FNDDS tables, found anywhere under ``raw_dir``; logs each header once."""
    tables = {}
    for name in TABLES:
        file = _find(raw_dir, name)
        tables[name] = pd.read_csv(file, low_memory=False)
        log(f"{name}: {len(tables[name])} rows; columns {list(tables[name].columns)}")
    return tables


def _is_single_nutrient(code: int) -> bool:
    return SINGLE_NUTRIENT_CODES[0] <= code <= SINGLE_NUTRIENT_CODES[1]


def ingredient_lists(
    t: Mapping[str, pd.DataFrame], usda_ndbs: set[int]
) -> dict[int, tuple[list[int], int]]:
    """food_code -> (sorted unique NDB numbers, number of distinct dropped ingredient codes).

    8-digit codes that are FNDDS foods are expanded recursively (calc.expand); only the keys of
    the expansion are kept. Dropped: single-nutrient codes and codes with no usda_foods row
    (including an 8-digit code that is not an FNDDS food).
    """
    survey = t["survey_fndds_food"]
    code_of = dict(zip(survey["fdc_id"].astype(int), survey["food_code"].astype(int), strict=True))
    food_codes = set(code_of.values())
    inp = t["input_food"]
    inp = inp[inp["fdc_id"].astype(int).isin(code_of)]

    recipes: dict[str, list[Line]] = {str(c): [] for c in food_codes}
    for fdc_id, sr_code in zip(inp["fdc_id"].astype(int), inp["sr_code"].astype(int), strict=True):
        if len(str(sr_code)) == FOOD_CODE_DIGITS and sr_code in food_codes:
            line = Line(grams=1.0, sub_recipe=str(sr_code))
        else:
            line = Line(grams=1.0, ndb=sr_code)
        recipes[str(code_of[fdc_id])].append(line)

    out = {}
    for code in sorted(food_codes):
        leaves = set(expand(str(code), recipes)) if recipes[str(code)] else set()
        kept = sorted(c for c in leaves if c in usda_ndbs and not _is_single_nutrient(c))
        out[code] = (kept, len(leaves) - len(kept))
    return out


def food_levels(t: Mapping[str, pd.DataFrame], log: Log = print) -> pd.DataFrame:
    """food_code, fat_level, saturated_fat_level, sugars_level, salt_level from the food's own
    values per 100 g. A value FNDDS does not report gives None (no level), never a guess."""
    nutrient = t["nutrient"].copy()
    nutrient["nbr"] = nutrient["nutrient_nbr"].map(_nbr)
    fn = t["food_nutrient"]
    used = set(pd.to_numeric(fn["nutrient_id"], errors="coerce").dropna().astype(int))
    by_id, by_nbr = {}, {}
    for col, key in LEVEL_SOURCES.items():
        nbr = usda.NUTRIENTS[key][0]
        match = nutrient[nutrient["nbr"] == nbr]
        if len(match) != 1:
            raise ValueError(f"nutrient_nbr {nbr} ({key}): {len(match)} rows in nutrient.csv")
        m = match.iloc[0]
        log(f"{nbr} {m['name']} {str(m['unit_name']).upper()} -> {col}")
        by_id[int(m["id"])] = col
        by_nbr[int(nbr)] = col
    # The FNDDS survey CSV keys food_nutrient.nutrient_id by the nutrient NUMBER (204), other FDC
    # downloads by nutrient.id (1004): use whichever the file has.
    if set(by_nbr) <= used:
        id_to_col, keyed = by_nbr, "nutrient_nbr"
    elif set(by_id) <= used:
        id_to_col, keyed = by_id, "nutrient.id"
    else:
        raise ValueError("food_nutrient.nutrient_id has neither the nutrient numbers "
                         f"{sorted(by_nbr)} nor the ids {sorted(by_id)}")
    log(f"food_nutrient.nutrient_id holds the {keyed}")

    fn = fn[fn["nutrient_id"].isin(id_to_col)]
    wide = fn.pivot_table(index="fdc_id", columns="nutrient_id", values="amount", aggfunc="first")
    wide = wide.rename(columns=id_to_col)

    survey = t["survey_fndds_food"][["fdc_id", "food_code"]]
    df = survey.merge(wide, left_on="fdc_id", right_index=True, how="left")
    out = pd.DataFrame({"food_code": df["food_code"].astype(int)})
    for col, key in LEVEL_SOURCES.items():
        values = df[col] if col in df else pd.Series(float("nan"), index=df.index)
        if key == "sodium_mg":
            out[col] = [levels.level_of("salt", levels.sodium_mg_to_salt_g(_f(v))) for v in values]
        else:
            out[col] = [levels.level_of(key, _f(v)) for v in values]
    if len(out) and out[list(LEVEL_SOURCES)].isna().all().all():
        raise ValueError("no FNDDS food has any level: the nutrient values were not matched")
    return out.reset_index(drop=True)


def _f(v) -> float | None:
    return None if pd.isna(v) else float(v)


def dish_aliases(aliases: pd.DataFrame, arab_dishes: pd.DataFrame) -> dict[str, str]:
    """English and transliterated aliases of the Arab dishes: alias -> dish slug."""
    slugs = set(arab_dishes["dish_slug"])
    rows = aliases[aliases["lang"].isin(["en", "translit"])]
    out = {}
    for node_id, alias in zip(rows["node_id"], rows["alias"], strict=True):
        if not str(node_id).startswith("dish:arab:"):
            continue
        slug = str(node_id).removeprefix("dish:arab:")
        if slug not in slugs:
            raise ValueError(f"aliases.csv names {node_id!r}, which is not in arab_dishes")
        alias = str(alias).strip()
        if alias:
            out.setdefault(alias, slug)
    return out


def alias_matcher(aliases: Iterable[str]) -> Callable[[str], str | None]:
    """A function: description -> the first (longest) alias found in it as whole words, any
    case, or None. "Rice" matches "Rice, white" but not "Licorice"."""
    ordered = sorted(set(aliases), key=lambda a: (-len(a), a.lower()))
    patterns = [(a, re.compile(rf"(?<!\w){re.escape(a)}(?!\w)", re.IGNORECASE)) for a in ordered]

    def match(description: str) -> str | None:
        for alias, pattern in patterns:
            if pattern.search(description):
                return alias
        return None

    return match


def is_beverage(wweia_category: int) -> bool:
    return any(lo <= int(wweia_category) <= hi for lo, hi in BEVERAGE_RANGES)


def exclusions(
    t: Mapping[str, pd.DataFrame],
    lists: Mapping[int, tuple[list[int], int]],
    aliases: pd.DataFrame,
    arab_dishes: pd.DataFrame,
    min_ingredients: int,
) -> pd.DataFrame:
    """One row per dropped food: food_code, description, reason, detail.

    Each food gets one reason, the first that applies in ``REASONS`` order: beverage (detail =
    WWEIA category), arab_dish_match (detail = the alias), few_ingredients (detail = count).
    """
    foods = _foods(t)
    match = alias_matcher(dish_aliases(aliases, arab_dishes))
    rows = []
    columns = (foods["food_code"], foods["description"], foods["wweia_category"])
    for code, desc, cat in zip(*columns, strict=True):
        if is_beverage(cat):
            rows.append((code, desc, "beverage", str(cat)))
            continue
        alias = match(desc)
        if alias is not None:
            rows.append((code, desc, "arab_dish_match", alias))
            continue
        n = len(lists.get(code, ([], 0))[0])
        if n < min_ingredients:
            rows.append((code, desc, "few_ingredients", str(n)))
    return pd.DataFrame(rows, columns=list(EXCLUDED_COLUMNS))


def _foods(t: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """food_code, fdc_id, description, wweia_category for every FNDDS food."""
    survey = t["survey_fndds_food"]
    food = t["food"][["fdc_id", "description"]]
    df = survey.merge(food, on="fdc_id", how="left")
    df["description"] = df["description"].fillna("").astype(str)
    return pd.DataFrame({
        "food_code": df["food_code"].astype(int),
        "fdc_id": df["fdc_id"].astype(int),
        "description": df["description"],
        "wweia_category": df["wweia_category_number"].astype(int),
    })


def split(food_codes: list[int], seed: int, val: float, test: float) -> dict[int, str]:
    """food_code -> train / val / test: shuffle the sorted codes with ``seed``; the first
    round(test x N) are test, the next round(val x N) val, the rest train."""
    codes = sorted(food_codes)
    random.Random(seed).shuffle(codes)
    n_test, n_val = round(test * len(codes)), round(val * len(codes))
    out = {}
    for i, code in enumerate(codes):
        out[code] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    return out


def sample_train(dishes: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Keep ``n`` training foods (chosen with ``seed``) and every val / test food."""
    train = dishes[dishes["split"] == "train"]
    if n >= len(train):
        return dishes
    keep = set(train.sample(n=n, random_state=seed)["food_code"])
    mask = (dishes["split"] != "train") | dishes["food_code"].isin(keep)
    return dishes[mask].reset_index(drop=True)


def build(
    raw_dir: Path,
    usda_foods: pd.DataFrame,
    aliases: pd.DataFrame,
    arab_dishes: pd.DataFrame,
    cfg: Mapping,
    log: Log = print,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(fndds_dishes, fndds_excluded) with the columns of docs/DATA_CONTRACTS.md §4.

    raw_dir: the FNDDS CSV folder; usda_foods: its ``ndb`` column says which ingredient codes
    have values; cfg: configs/m1.yaml (split_seed, fndds_val_fraction, fndds_test_fraction,
    fndds_min_ingredients).
    """
    t = read_tables(raw_dir, log)
    foods = _foods(t)
    lists = ingredient_lists(t, set(pd.to_numeric(usda_foods["ndb"]).astype(int)))
    excluded = exclusions(t, lists, aliases, arab_dishes, int(cfg["fndds_min_ingredients"]))
    kept = foods[~foods["food_code"].isin(excluded["food_code"])].copy()
    kept["ingredient_ndbs"] = [lists[c][0] for c in kept["food_code"]]
    kept["n_dropped_ingredients"] = [lists[c][1] for c in kept["food_code"]]
    kept = kept.merge(food_levels(t, log), on="food_code", how="left")
    which = split(
        kept["food_code"].tolist(), int(cfg["split_seed"]),
        float(cfg["fndds_val_fraction"]), float(cfg["fndds_test_fraction"]),
    )
    kept["split"] = kept["food_code"].map(which)
    kept = kept.sort_values("food_code").reset_index(drop=True)
    excluded = excluded.sort_values(["reason", "food_code"]).reset_index(drop=True)
    return kept[list(DISH_COLUMNS)], excluded
