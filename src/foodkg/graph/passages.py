"""Text RAG passages (``passages``): the graph's facts as plain sentences. Owner: Member 1 (J22).

    rows = build(dishes, label_values, nutrients, arab_recipes, rules)
    problems(rows, dishes, rules)               # [] = complete, ids unique
    level_mismatches(label_values, edges)       # [] = same levels as graph v0

One passage per line of ``processed/passages.jsonl`` (docs/DATA_CONTRACTS.md §4):
    recipe     one per dish. Training dish: its book lines with grams, a line that names another
               recipe followed by that recipe's lines. Test dish: its LU list, never its book
               recipe (rule 17)
    table_row  one per dish: its label values (``arab.label_values``: LU for test dishes; book
               fat + calculated values for training dishes), never a calculator_only row. A value
               nobody has is left out, never written as 0
    rule       one per rule of rules.csv: the rule in the graph's words and the guideline's quote
    cutoff     the 4 sentences of ``levels.cutoff_sentences``

LEAKAGE: built only from the graph's own sources. This module never opens data/test/.
"""

from __future__ import annotations

import math

import pandas as pd

from foodkg import levels, schema

KINDS = ("recipe", "table_row", "rule", "cutoff")
COLUMNS = ("passage_id", "kind", "dish", "text", "source", "source_ref")
_RULE_WORDS = {"limit_for": "is a limit for", "avoid_for": "should be avoided with"}


def _passage(pid: str, kind: str, dish: str | None, text: str, source: str, ref: str) -> dict:
    return dict(zip(COLUMNS, (pid, kind, dish, text, source, ref), strict=True))


def _has(value) -> bool:
    return value is not None and not (isinstance(value, float) and math.isnan(value))


# ---------------------------------------------------------------- recipes


def _sorted_lines(recipes: pd.DataFrame, book_no: str) -> list[dict]:
    rows = recipes[(recipes["recipe_source"] == "aub_book")
                   & (recipes["book_no"].str.strip() == book_no)].to_dict("records")
    return sorted(rows, key=lambda r: float(r["line_no"]))


def book_text(recipes: pd.DataFrame, book_no: str, stack: tuple[str, ...] = ()) -> str:
    """``500 g Lamb, 100 g Onion, 120 g Basic stuffing (made of: 50 g Rice, ...)``."""
    if book_no in stack:
        raise ValueError(f"sub-recipe cycle: {' -> '.join(stack + (book_no,))}")
    rows = _sorted_lines(recipes, book_no)
    if not rows:
        raise ValueError(f"arab_recipes has no lines for book recipe {book_no}")
    parts = []
    for r in rows:
        grams, text = r["grams"].strip(), r["ingredient_text"].strip()
        part = f"{grams} g {text}" if grams else text
        sub = r["sub_recipe_book_no"].strip()
        if sub:
            part += f" (made of: {book_text(recipes, sub, stack + (book_no,))})"
        parts.append(part)
    return ", ".join(parts)


def _recipe(dish: dict, split: str, recipes: pd.DataFrame) -> dict:
    slug = dish["dish_slug"]
    if split == "test":
        rows = recipes[(recipes["recipe_source"] == "lu_table1") & (recipes["dish_slug"] == slug)]
        if len(rows) != 1:
            raise ValueError(f"test dish {slug} has {len(rows)} LU lists, expected 1")
        text, source = rows.iloc[0]["ingredient_text"].strip(), "lu"
        ref = rows.iloc[0]["recipe_ref"]
    else:
        no = str(dish["book_no"]).strip()
        text, source, ref = book_text(recipes, no), "aub", _sorted_lines(recipes, no)[0][
            "recipe_ref"]
    return _passage(f"p_rec_{slug}", "recipe", dish["dish_id"],
                    f"{dish['name_en']}: {text.rstrip('.')}.", source, ref)


# ---------------------------------------------------------------- table rows


def number(nutrient: str, value: float, sodium: bool = False) -> str:
    """The value with 1 decimal, or more when 1 decimal would put it in another level."""
    def level(x: float) -> str | None:
        return levels.level_of(nutrient, levels.sodium_mg_to_salt_g(x) if sodium else x)

    for digits in range(1, 7):
        x = round(value, digits)
        if level(x) == level(value):
            return f"{x:.{digits}f}".rstrip("0").rstrip(".")
    return repr(value)


def _table_row(dish: dict, label: dict, refs: dict[tuple[str, str], str]) -> dict | None:
    parts, sources = [], []
    for n, unit in (("fat", "g fat"), ("saturated_fat", "g saturated fat"),
                    ("sugars", "g sugars"), ("salt", "mg sodium")):
        value = label[n]
        if not _has(value):
            continue
        if n == "salt":                       # the tables print sodium: salt g = mg x 2.5 / 1000
            mg = value * 1000.0 / levels.SALT_PER_SODIUM
            parts.append(f"{number(n, mg, sodium=True)} {unit}")
        else:
            parts.append(f"{number(n, value)} {unit}")
        if label[f"{n}_source"] not in sources:
            sources.append(label[f"{n}_source"])
    if not parts:
        return None
    slug = dish["dish_slug"]
    ref = "; ".join(f"calc_values book:{dish['book_no']}" if s == "calc" else refs[(slug, s)]
                    for s in sources)
    values = parts[0] if len(parts) == 1 else f"{', '.join(parts[:-1])} and {parts[-1]}"
    return _passage(f"p_tbl_{slug}", "table_row", dish["dish_id"],
                    f"{dish['name_en']} has {values} per 100 g.", "+".join(sources), ref)


# ---------------------------------------------------------------- rules and cutoffs


def _rule(r: dict) -> dict:
    said = (f"{r['nutrient'].replace('_', ' ').capitalize()}: {r['level']} "
            f"{_RULE_WORDS[r['relation']]} {r['condition'].replace('_', ' ')}.")
    return _passage(f"p_rule_{r['rule_id']}", "rule", None,
                    f"{said} {r['guideline']}: \"{r['quote'].strip()}\"", "manual",
                    f"rules.csv {r['rule_id']}")


def build(dishes: pd.DataFrame, labels: pd.DataFrame, nutrients: pd.DataFrame,
          recipes: pd.DataFrame, rules: pd.DataFrame) -> list[dict]:
    """Every passage, in a fixed order: recipes, table rows, rules, cutoffs.

    ``dishes``: ``arab.dishes()``; ``labels``: ``arab.label_values(calc_values)``;
    ``nutrients``: ``arab.published()``; ``recipes``: ``arab_recipes`` read as text.
    """
    recipes = recipes.fillna("").astype(str)
    by_slug = {r["dish_slug"]: r for r in labels.to_dict("records")}
    refs = {(r["dish_slug"], r["source"]): r["source_ref"]
            for r in nutrients[nutrients["use"] == "label"].to_dict("records")}
    used = [d for d in dishes.to_dict("records") if d["dish_slug"] in by_slug]
    out = [_recipe(d, by_slug[d["dish_slug"]]["split"], recipes) for d in used]
    rows = [_table_row(d, by_slug[d["dish_slug"]], refs) for d in used]
    out += [r for r in rows if r]
    out += [_rule(r) for r in rules.to_dict("records")]
    out += [_passage(f"p_cut_{n}", "cutoff", None, s, "manual",
                     "foodkg.levels (UK front-of-pack criteria, per 100 g)")
            for n, s in zip(levels.CUTOFFS, levels.cutoff_sentences(), strict=True)]
    return out


# ---------------------------------------------------------------- checks


def problems(rows: list[dict], labels: pd.DataFrame, rules: pd.DataFrame) -> list[str]:
    """What is missing or wrong ([] = ready): ids, kinds, one recipe per dish, every rule."""
    out = []
    ids = [r["passage_id"] for r in rows]
    if len(set(ids)) != len(ids):
        out.append("two passages have the same passage_id")
    n = {k: sum(r["kind"] == k for r in rows) for k in KINDS}
    want = {"recipe": len(labels), "rule": len(rules), "cutoff": len(levels.CUTOFFS)}
    out += [f"{n[k]} {k} passages, expected {w}" for k, w in want.items() if n[k] != w]
    with_values = {r["dish_id"] for r in labels.to_dict("records")
                   if any(_has(r[x]) for x in levels.NUTRIENTS)}
    if {r["dish"] for r in rows if r["kind"] == "table_row"} != with_values:
        out.append("the table_row passages do not cover the dishes that have label values")
    out += [f"{r['passage_id']}: empty text" for r in rows if not r["text"].strip()]
    return out


def level_mismatches(labels: pd.DataFrame, edges: pd.DataFrame) -> list[str]:
    """Dishes whose label values give other levels than the graph's has_level edges: text RAG and
    graph RAG must see the same information (``calc_values`` may be newer than the graph)."""
    has = edges[(edges["relation"] == "has_level")
                & edges["head"].str.startswith("dish:arab:") & (edges["source"] != "m1")]
    graph: dict[str, set[str]] = {}
    for head, tail in zip(has["head"], has["tail"], strict=True):
        graph.setdefault(head, set()).add(tail)
    out = []
    for r in labels.to_dict("records"):
        mine = {schema.level_id(n, levels.level_of(n, r[n])) for n in levels.NUTRIENTS
                if _has(r[n])}
        if mine != graph.get(r["dish_id"], set()):
            diff = sorted(mine ^ graph.get(r["dish_id"], set()))
            out.append(f"{r['dish_id']}: {', '.join(diff)} only in one of the two")
    return out
