"""USDA FoodData Central: constants and the loaders behind usda_foods.csv (script 01).

Owner: Member 1. Scripts 01 (usda_foods), 02 (FNDDS) and 03b (calculator) use these.

FoodData Central names a nutrient two ways: ``nutrient.nutrient_nbr`` is the old SR number and
is the same in SR Legacy, Foundation Foods and FNDDS; ``nutrient.id`` is FDC's own id (what
``food_nutrient.nutrient_id`` stores). Select by nutrient_nbr, then print the FDC name and unit
from nutrient.csv in the script log, so a person confirms them once (docs/VALIDATION.md).

    sr = read_sr_legacy(path("usda_raw_dir"))                       # 7,793 SR Legacy foods
    ars = read_ars_ingredient_values(path("fndds_ingredient_values"))
    codes = fndds_ingredient_codes(path("fndds_raw_dir"))
    foods = build_usda_foods(sr, ars, codes)                         # -> usda_foods.csv

Values: SR Legacy first; FNDDS ingredient codes SR Legacy lacks get the ARS values; empty SR
cells are filled from ARS (D4). Empty stays empty: a value USDA does not report is NaN, never 0.
"""

from __future__ import annotations

from collections.abc import Callable
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pandas as pd

from foodkg import levels

# our column in usda_foods.csv -> (SR nutrient number, FDC nutrient id, unit per 100 g)
NUTRIENTS = {
    "fat": ("204", 1004, "g"),  # Total lipid (fat)
    "saturated_fat": ("606", 1258, "g"),  # Fatty acids, total saturated
    "sugars": ("269", 2000, "g"),  # Sugars, total (incl. NLEA)
    "sodium_mg": ("307", 1093, "mg"),  # Sodium, Na
    "water": ("255", 1051, "g"),  # Water
    "energy_kcal": ("208", 1008, "kcal"),  # Energy (for checks only)
}
# The five value columns of usda_foods.csv (energy is only for checks, not written).
VALUE_COLUMNS = ("fat", "saturated_fat", "sugars", "sodium_mg", "water")
# Column order of usda_foods.csv (docs/DATA_CONTRACTS.md §4).
USDA_FOODS_COLUMNS = (
    "ndb", "fdc_id", "description", "food_category",
    "fat", "saturated_fat", "sugars", "sodium_mg", "salt", "water", "value_source",
)

# FNDDS 2021-2023 counts from the USDA documentation, for sanity checks in script 02.
FNDDS_FOODS_AND_BEVERAGES = 5432
FNDDS_BEVERAGES = 605

# usda_foods.csv value_source column: where a row's values came from (docs/DATA_CONTRACTS.md).
VALUE_SOURCES = ("sr_legacy", "fndds_ingredient", "sr_legacy+fndds_fill")

# Wide-format fallback for the ARS file: words that identify each nutrient's column.
_ARS_WIDE_NAMES = {
    "fat": ("total fat", "total lipid"),
    "saturated_fat": ("total saturated",),
    "sugars": ("sugars, total", "total sugars"),
    "sodium_mg": ("sodium",),
    "water": ("water",),
}

Log = Callable[[str], None]


def nutrient_nbr(value) -> str:
    """'204', 204, '204.0' -> '204'. Keep decimals that matter ('269.3' stays '269.3').

    Never use int(float(x)): it would merge 269 (total sugars) with 269.3 (sugars, NLEA).
    Empty or NaN -> ''.
    """
    if value is None:
        return ""
    s = str(value).strip()
    if s == "" or s.lower() == "nan":
        return ""
    try:
        d = Decimal(s)
    except InvalidOperation:
        return s
    if d == d.to_integral_value():
        return str(int(d))
    return format(d.normalize(), "f")


def _find(raw_dir: Path, name: str) -> Path:
    try:
        return next(Path(raw_dir).rglob(name))
    except StopIteration:
        raise FileNotFoundError(f"{name} not found under {raw_dir}") from None


def _codes(nbrs: dict[str, str]) -> dict[str, str]:
    """our column -> SR nutrient number, for the value columns only."""
    return {col: nbrs[col] for col in VALUE_COLUMNS}


def read_sr_legacy(raw_dir: Path, log: Log = print) -> pd.DataFrame:
    """One row per SR Legacy food: ndb, fdc_id, description, food_category,
    fat, saturated_fat, sugars, sodium_mg, water (per 100 g; NaN = not reported)."""
    read = lambda name: pd.read_csv(_find(raw_dir, name), low_memory=False)  # noqa: E731
    food = read("food.csv")
    sr_food = read("sr_legacy_food.csv")
    food_nutrient = read("food_nutrient.csv")
    nutrient = read("nutrient.csv")
    category = read("food_category.csv")

    nutrient["nbr"] = nutrient["nutrient_nbr"].map(nutrient_nbr)
    fdc_ids = {}
    for col, nbr in _codes({c: v[0] for c, v in NUTRIENTS.items()}).items():
        match = nutrient[nutrient["nbr"] == nbr]
        if len(match) != 1:
            raise ValueError(f"nutrient_nbr {nbr} ({col}): {len(match)} rows in nutrient.csv")
        m = match.iloc[0]
        log(f"{nbr} {m['name']} {str(m['unit_name']).upper()} -> {col}")
        fdc_ids[int(m["id"])] = col

    fn = food_nutrient[food_nutrient["nutrient_id"].isin(fdc_ids)]
    wide = fn.pivot_table(index="fdc_id", columns="nutrient_id", values="amount", aggfunc="first")
    wide = wide.rename(columns=fdc_ids)

    df = sr_food.rename(columns={"NDB_number": "ndb"})[["fdc_id", "ndb"]]
    df = df.merge(food[["fdc_id", "description", "food_category_id"]], on="fdc_id", how="left")
    cats = category.set_index("id")["description"]
    df["food_category"] = df["food_category_id"].map(cats)
    df = df.merge(wide, left_on="fdc_id", right_index=True, how="left")
    for col in VALUE_COLUMNS:
        if col not in df:
            df[col] = float("nan")
        df[col] = df[col].astype(float)
    df["ndb"] = df["ndb"].astype(int)
    return df[["ndb", "fdc_id", "description", "food_category", *VALUE_COLUMNS]]


def _header_frame(xlsx: Path) -> pd.DataFrame:
    """The first sheet whose 'Ingredient code' row is found, with that row as the header."""
    for _, sheet in pd.read_excel(xlsx, header=None, sheet_name=None).items():
        first = sheet.iloc[:, 0].astype(str).str.strip().str.lower()
        rows = first.index[first == "ingredient code"]
        if len(rows):
            r = rows[0]
            df = sheet.iloc[r + 1:].copy()
            df.columns = [str(c).strip() for c in sheet.iloc[r]]
            return df.dropna(how="all")
    raise ValueError(f"no row starting with 'Ingredient code' in {xlsx}")


def read_ars_ingredient_values(xlsx: Path, log: Log = print) -> pd.DataFrame:
    """ndb, description and the same five nutrients from the ARS 'Ingredient Nutrient Values'.

    The file is one row per ingredient x nutrient (Ingredient code, Ingredient description,
    Nutrient code, Nutrient description, a value column); it is pivoted to one row per
    ingredient. If it is one column per nutrient instead, the five columns are picked by name.
    """
    df = _header_frame(xlsx)
    cols = {c.lower(): c for c in df.columns}
    code_col, desc_col = cols["ingredient code"], cols["ingredient description"]
    df = df[pd.to_numeric(df[code_col], errors="coerce").notna()].copy()
    df["ndb"] = pd.to_numeric(df[code_col]).astype(int)
    wanted = {v[0]: c for c, v in NUTRIENTS.items() if c in VALUE_COLUMNS}

    if "nutrient code" in cols:
        ncode = cols["nutrient code"]
        ndesc = cols.get("nutrient description")
        known = {code_col, desc_col, ncode, ndesc}
        rest = [c for c in df.columns if c not in known]
        value_col = next((c for c in rest if any(w in c.lower() for w in ("value", "amount"))),
                         None)
        if value_col is None:
            value_col = next(c for c in rest if pd.to_numeric(df[c], errors="coerce").notna().any())
        log(f"ARS file: long format, value column {value_col!r}")
        df["nbr"] = df[ncode].map(nutrient_nbr)
        df = df[df["nbr"].isin(wanted)]
        if ndesc:
            for nbr, name in df.groupby("nbr")[ndesc].first().items():
                log(f"ARS {nbr} {name} -> {wanted[nbr]}")
        df["value"] = pd.to_numeric(df[value_col], errors="coerce")
        wide = df.pivot_table(index="ndb", columns="nbr", values="value", aggfunc="first")
        wide = wide.rename(columns=wanted)
        desc = df.groupby("ndb")[desc_col].first()
        out = wide.join(desc).reset_index().rename(columns={desc_col: "description"})
    else:
        out = df[["ndb", desc_col]].rename(columns={desc_col: "description"})
        for col, words in _ARS_WIDE_NAMES.items():
            hits = [c for c in df.columns if any(w in c.lower() for w in words)]
            if len(hits) != 1:
                raise ValueError(f"ARS wide format: {col} matches columns {hits}")
            log(f"ARS file: wide format, column {hits[0]!r} -> {col}")
            out[col] = pd.to_numeric(df[hits[0]], errors="coerce").to_numpy()
        out = out.groupby("ndb", as_index=False).first()
    for col in VALUE_COLUMNS:
        if col not in out:
            out[col] = float("nan")
        out[col] = out[col].astype(float)
    return out[["ndb", "description", *VALUE_COLUMNS]]


def fndds_ingredient_codes(fndds_raw_dir: Path) -> set[int]:
    """Every input_food.sr_code that is an NDB number (not an 8-digit FNDDS food code)."""
    input_food = pd.read_csv(_find(fndds_raw_dir, "input_food.csv"), low_memory=False)
    codes = pd.to_numeric(input_food["sr_code"], errors="coerce").dropna().astype(int)
    return {c for c in codes if c > 0 and len(str(c)) != 8}


def build_usda_foods(sr: pd.DataFrame, ars: pd.DataFrame, fndds_codes: set[int]) -> pd.DataFrame:
    """SR Legacy first; add FNDDS codes SR lacks (values from ARS); fill empty SR cells from
    ARS. Adds salt = levels.sodium_mg_to_salt_g(sodium_mg) and value_source."""
    out = sr.copy()
    out["value_source"] = "sr_legacy"
    ars_by_ndb = ars.drop_duplicates("ndb").set_index("ndb")

    # (b) fill empty SR cells from ARS when it has the same code
    common = out["ndb"].isin(ars_by_ndb.index)
    filled = pd.Series(False, index=out.index)
    for col in VALUE_COLUMNS:
        fill = out.loc[common, "ndb"].map(ars_by_ndb[col])
        take = out.loc[common, col].isna() & fill.notna()
        idx = take[take].index
        out.loc[idx, col] = fill[idx]
        filled.loc[idx] = True
    out.loc[filled, "value_source"] = "sr_legacy+fndds_fill"

    # (a) add the FNDDS ingredient codes SR Legacy lacks, with their ARS values
    new_codes = sorted((set(fndds_codes) - set(out["ndb"])) & set(ars_by_ndb.index))
    if new_codes:
        add = ars_by_ndb.loc[new_codes].reset_index()
        add["fdc_id"] = pd.NA
        add["food_category"] = ""
        add["value_source"] = "fndds_ingredient"
        out = pd.concat([out, add[out.columns]], ignore_index=True)

    out["fdc_id"] = out["fdc_id"].astype("Int64")
    out["ndb"] = out["ndb"].astype(int)
    out["salt"] = [levels.sodium_mg_to_salt_g(v) for v in out["sodium_mg"]]
    out["salt"] = out["salt"].astype(float)
    if out["ndb"].duplicated().any():
        raise ValueError(f"duplicated NDB numbers: {out.loc[out['ndb'].duplicated(), 'ndb'][:5]}")
    return out[list(USDA_FOODS_COLUMNS)].sort_values("ndb").reset_index(drop=True)
