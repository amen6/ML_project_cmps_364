"""Shared ids, names and column lists for the knowledge graph.

Every member imports names from here, so the same thing always has the same id
(cond:high_blood_pressure, never cond:hypertension in one file and cond:hbp in another).
Owner: Member 1. Change only through a pull request that everyone sees, and update
docs/DATA_CONTRACTS.md in the same pull request.

Id formats
    dish:arab:<slug>        e.g. dish:arab:tabbouleh       (slug: lowercase, a-z 0-9 and _)
    dish:fndds:<food code>  e.g. dish:fndds:58100100       (USDA FNDDS 2021-2023 8-digit food code)
    ing:<ndb>               e.g. ing:11529                 (USDA NDB number = FNDDS ingredient code)
    level:<nutrient>:<lvl>  e.g. level:sugars:high
    allergen:<name>         e.g. allergen:sesame            (names in ALLERGENS)
    cond:<name>             e.g. cond:diabetes              (names in CONDITIONS)

Why NDB numbers for ingredients (docs/DECISIONS.md, D3): FNDDS lists each food's ingredients by
their NDB number ("SR code"), and SR Legacy and Foundation Foods both carry the NDB number, so one
key joins all three without a crosswalk. The FDC id is kept as a column in usda_foods.csv.
"""

from __future__ import annotations

import hashlib
import re

from foodkg.levels import LEVELS, NUTRIENTS

NODE_TYPES = ("dish", "ing", "level", "allergen", "cond")
DISH_ORIGINS = ("arab", "fndds")

# The five conditions in the plan.
CONDITIONS = ("diabetes", "high_blood_pressure", "heart_disease", "overweight", "kidney_disease")

# The 14 EU allergen groups (Regulation (EU) No 1169/2011, Annex II), as short ids.
# Map ingredients by the Annex II wording, not by everyday usage (docs/DECISIONS.md, D11).
ALLERGENS = (
    "gluten",        # cereals containing gluten: wheat (incl. bulgur, freekeh, semolina,
                     # moghrabieh, flour, bread), rye, barley, oats
    "crustaceans",
    "egg",
    "fish",
    "peanuts",
    "soy",           # Annex II exempts fully refined soybean oil
    "milk",          # milk and milk products: yoghurt, laban, labneh, cheese, butter, ghee, kishk
    "tree_nuts",     # ONLY the 8 Annex II nuts: almond, hazelnut, walnut, cashew, pecan, Brazil
                     # nut, pistachio, macadamia. Pine nuts are NOT in the list -> none
    "celery",
    "mustard",
    "sesame",        # sesame seeds and products: tahini, sesame oil
    "sulphites",     # added sulphur dioxide/sulphites > 10 mg/kg: not visible in ingredient lists
    "lupin",
    "molluscs",
)

# relation -> (allowed head node types, tail node type)
RELATIONS = {
    "contains": (("dish",), "ing"),               # FNDDS ingredient list, or LLM extraction
    "has_level": (("dish", "ing"), "level"),      # dish: LU / AUB / calculated / FNDDS; ing: USDA
    "in_group": (("ing",), "allergen"),           # hand-made allergen map
    "limit_for": (("level",), "cond"),            # rules.csv
    "avoid_for": (("level",), "cond"),            # rules.csv
    "may_contain": (("dish",), "ing"),            # predicted by M1, always shown as predicted
}

# Where an edge comes from (docs/DATA_CONTRACTS.md §5 says which relation uses which):
#   lu     Lebanese University lab measurements (test dishes' levels)
#   aub    AUB 1970 book, Section IVb (training dishes' fat level)
#   calc   our recipe calculator, book grams x USDA (training dishes' other levels)
#   fndds  USDA FNDDS 2021-2023 (Western dishes: ingredients and levels)
#   usda   USDA per-100 g values (ingredient levels)
#   llm    LLM extraction (Arab dishes' ingredients)
#   manual hand-made files (allergen map, rules)
#   m1     M1 predictions and repairs
SOURCES = ("lu", "aub", "calc", "fndds", "usda", "llm", "manual", "m1")

# Which sources may produce which relation ("dish:" / "ing:" split the two has_level kinds).
RELATION_SOURCES = {
    "contains": ("fndds", "llm", "m1"),
    "has_level:dish": ("lu", "aub", "calc", "fndds", "m1"),
    "has_level:ing": ("usda",),
    "in_group": ("manual",),
    "limit_for": ("manual",),
    "avoid_for": ("manual",),
    "may_contain": ("m1",),
}

STATUSES = ("extracted", "verified", "predicted", "removed")
SPLITS = ("train", "test", "")  # "" for edges that do not belong to an Arab dish

EDGE_COLUMNS = (
    "edge_id", "head", "relation", "tail", "source", "source_ref",
    "confidence", "status", "evidence", "split",
)
NODE_COLUMNS = ("node_id", "type", "name", "name_ar")

_SLUG = re.compile(r"^[a-z0-9_]+$")
_DIGITS = re.compile(r"^[0-9]+$")


# ---------------------------------------------------------------- ids


def dish_id(slug: str | int, origin: str = "arab") -> str:
    """dish:arab:<slug> or dish:fndds:<8-digit food code>."""
    if origin not in DISH_ORIGINS:
        raise ValueError(f"unknown dish origin {origin!r}; expected one of {DISH_ORIGINS}")
    slug = str(slug)
    if origin == "arab" and not _SLUG.match(slug):
        raise ValueError(f"Arab dish slug must be lowercase a-z, 0-9 and _: {slug!r}")
    if origin == "fndds" and not (_DIGITS.match(slug) and len(slug) == 8):
        raise ValueError(f"FNDDS food codes have 8 digits: {slug!r}")
    return f"dish:{origin}:{slug}"


def ing_id(ndb: int | str) -> str:
    """ing:<ndb>: the USDA NDB number of the ingredient (= FNDDS 'ingredient code', 'SR code').

    Pass the number, not the FDC id: SR Legacy's NDB numbers look like 11529 (tomatoes, raw),
    FDC ids like 170457. usda_foods.csv has both columns.
    """
    ndb = str(ndb).strip()
    if ndb.endswith(".0"):  # pandas reads integer columns with gaps as floats
        ndb = ndb[:-2]
    if not _DIGITS.match(ndb) or int(ndb) == 0:
        raise ValueError(f"an ingredient id is a positive USDA NDB number, got {ndb!r}")
    return f"ing:{int(ndb)}"


def level_id(nutrient: str, level: str) -> str:
    if nutrient not in NUTRIENTS:
        raise ValueError(f"unknown nutrient {nutrient!r}; expected one of {NUTRIENTS}")
    if level not in LEVELS:
        raise ValueError(f"unknown level {level!r}; expected one of {LEVELS}")
    return f"level:{nutrient}:{level}"


def allergen_id(name: str) -> str:
    if name not in ALLERGENS:
        raise ValueError(f"unknown allergen {name!r}; expected one of {ALLERGENS}")
    return f"allergen:{name}"


def cond_id(name: str) -> str:
    if name not in CONDITIONS:
        raise ValueError(f"unknown condition {name!r}; expected one of {CONDITIONS}")
    return f"cond:{name}"


def node_type(node: str) -> str:
    """'dish:arab:tabbouleh' -> 'dish'."""
    kind = node.split(":", 1)[0]
    if kind not in NODE_TYPES:
        raise ValueError(f"bad node id {node!r}")
    return kind


def edge_id(head: str, relation: str, tail: str, source: str) -> str:
    """Deterministic short hash, so an edge keeps its id through every rebuild and repair.

    The test set's gold_edge_ids point at these ids, so never change this function after
    gate 1.
    """
    if relation not in RELATIONS:
        raise ValueError(f"unknown relation: {relation}")
    key = f"{head}|{relation}|{tail}|{source}".encode()
    return "e_" + hashlib.sha1(key).hexdigest()[:12]


# ---------------------------------------------------------------- the GNN graph


def in_gnn_graph(head: str, relation: str) -> bool:
    """True if M1 may pass messages over this edge.

    Only dish-contains-ingredient, ingredient-has_level and ingredient-in_group edges
    (plus their reverses, which to_pyg.py adds). NEVER dish has_level: those are the
    labels M1 predicts, so putting them in the graph would let it read the answer.
    Rule edges and M1's own may_contain predictions are for answering only.
    """
    if relation == "contains" or relation == "in_group":
        return True
    if relation == "has_level":
        return node_type(head) == "ing"
    return False


# ---------------------------------------------------------------- checking rows


def validate_edge(row: dict) -> list[str]:
    """Return a list of problems with one edges.csv row (empty list = the row is fine).

    Use it in tests and at the end of 04_build_graph.py / 07_detect_repair.py.
    """
    problems = []
    missing = [c for c in EDGE_COLUMNS if c not in row]
    if missing:
        return [f"missing columns {missing}"]
    rel = row["relation"]
    if rel not in RELATIONS:
        return [f"unknown relation {rel!r}"]
    head_types, tail_type = RELATIONS[rel]
    try:
        if node_type(row["head"]) not in head_types:
            problems.append(f"{rel} head must be {head_types}, got {row['head']!r}")
        if node_type(row["tail"]) != tail_type:
            problems.append(f"{rel} tail must be {tail_type}, got {row['tail']!r}")
    except ValueError as err:
        problems.append(str(err))
    if row["source"] not in SOURCES:
        problems.append(f"unknown source {row['source']!r}")
    else:
        key = rel
        if rel == "has_level":
            key = f"has_level:{row['head'].split(':', 1)[0]}"
        allowed = RELATION_SOURCES.get(key, ())
        if allowed and row["source"] not in allowed:
            problems.append(f"{key} edges come from {allowed}, not {row['source']!r}")
    if row["status"] not in STATUSES:
        problems.append(f"unknown status {row['status']!r}")
    split = row["split"] if isinstance(row["split"], str) else ""
    if split not in SPLITS:
        problems.append(f"split must be train, test or empty, got {row['split']!r}")
    if rel == "may_contain" and row["status"] != "predicted":
        problems.append("may_contain edges must have status 'predicted'")
    if row["source"] == "m1" and row["status"] not in ("predicted", "removed"):
        problems.append("edges added by M1 must have status 'predicted'")
    if row["source"] in SOURCES and rel in RELATIONS:
        expected = edge_id(row["head"], rel, row["tail"], row["source"])
        if row["edge_id"] != expected:
            problems.append(f"edge_id should be {expected}, got {row['edge_id']!r}")
    return problems
