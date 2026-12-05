"""Build the knowledge graph (script 04): nodes.csv and edges.csv (graph v0). Owner: Member 1.

    from foodkg.graph import build
    nodes, edges, stats, skipped = build.build(build.Inputs(...))

Every input except the manual Arab tables is optional: the graph has what its inputs allow,
and ``skipped`` says what was left out (playbook J15: the partial graph). Edges
(docs/DATA_CONTRACTS.md §5, playbook J19):

- Arab contains (llm / extracted): arab_extracted + usda_links; a training dish's book
  recipe (sub-recipe lines expanded into the sub-recipe's linked ingredients), a test dish's
  LU list (rule 17); one edge per (dish, ndb), from the line with the best link_score.
- FNDDS contains (fndds / verified): fndds_dishes.ingredient_ndbs.
- ingredient has_level (usda / verified): usda_foods via levels.level_of, salt from sodium.
- in_group (manual / verified): allergen_map rows whose allergen is not none.
- dish has_level (verified): arab.label_values (test: lu; train: aub fat + calc) and the
  fndds_dishes levels (fndds).
- limit_for / avoid_for (manual / verified): rules.csv, source_ref "rules.csv r07".

LEAKAGE: dish levels come only from arab.label_values, which never reads a calculator_only row
(rule 16). Every row passes schema.validate_edge, or build() raises.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

import pandas as pd

from foodkg import levels, schema
from foodkg.data import arab

Log = Callable[[str], None]


@dataclass
class Inputs:
    """The frames build() reads; None = not there yet (that part is skipped)."""

    dishes: pd.DataFrame                       # arab.dishes()
    nutrients: pd.DataFrame                    # arab.published()
    splits: dict                               # arab.split()
    usda_foods: pd.DataFrame | None = None     # processed/usda_foods.csv
    fndds_dishes: pd.DataFrame | None = None   # processed/fndds_dishes.parquet
    extracted: list[dict] | None = None        # processed/arab_extracted.jsonl
    usda_links: pd.DataFrame | None = None     # processed/usda_links.csv
    calc_values: pd.DataFrame | None = None    # processed/calc_values.csv
    allergen_map: pd.DataFrame | None = None   # data/manual/allergen_map.csv
    rules: pd.DataFrame | None = None          # data/manual/rules.csv
    aliases: pd.DataFrame | None = None        # data/manual/aliases.csv (Arabic node names)
    skipped: list[str] = field(default_factory=list)


def edge(head: str, relation: str, tail: str, source: str, source_ref: str,
         confidence: float = 1.0, status: str = "verified", evidence: str = "",
         split: str = "") -> dict:
    return {"edge_id": schema.edge_id(head, relation, tail, source), "head": head,
            "relation": relation, "tail": tail, "source": source, "source_ref": source_ref,
            "confidence": float(confidence), "status": status, "evidence": evidence,
            "split": split}


def _empty(df: pd.DataFrame | None) -> bool:
    return df is None or len(df) == 0


def _num(v) -> float | None:
    if v is None or (isinstance(v, str) and not v.strip()):
        return None
    f = float(v)
    return None if math.isnan(f) else f


# ---------------------------------------------------------------- fixed nodes


def _arabic_names(aliases: pd.DataFrame | None) -> dict[str, str]:
    """node_id -> its first Arabic alias (aliases.csv), for allergen and condition nodes."""
    if _empty(aliases):
        return {}
    ar = aliases[aliases["lang"] == "ar"]
    return ar.drop_duplicates("node_id").set_index("node_id")["alias"].to_dict()


def fixed_nodes(aliases: pd.DataFrame | None = None) -> list[dict]:
    """The 12 level nodes, the 14 allergens and the 5 conditions."""
    ar = _arabic_names(aliases)
    rows = [{"node_id": schema.level_id(n, lv), "type": "level",
             "name": f"{n.replace('_', ' ')} {lv}", "name_ar": ""}
            for n in levels.NUTRIENTS for lv in levels.LEVELS]
    for a in schema.ALLERGENS:
        node = schema.allergen_id(a)
        rows.append({"node_id": node, "type": "allergen", "name": a.replace("_", " "),
                     "name_ar": ar.get(node, "")})
    for c in schema.CONDITIONS:
        node = schema.cond_id(c)
        rows.append({"node_id": node, "type": "cond", "name": c.replace("_", " "),
                     "name_ar": ar.get(node, "")})
    return rows


# ---------------------------------------------------------------- edges


def fndds_edges(fndds_dishes: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    """(dish nodes, edges): FNDDS contains (fndds / verified) and dish has_level (fndds)."""
    nodes, edges = [], []
    for r in fndds_dishes.to_dict("records"):
        dish = schema.dish_id(str(int(r["food_code"])), origin="fndds")
        ref = str(int(r["food_code"]))
        nodes.append({"node_id": dish, "type": "dish", "name": r["description"], "name_ar": ""})
        for ndb in r["ingredient_ndbs"]:
            edges.append(edge(dish, "contains", schema.ing_id(ndb), "fndds", ref))
        for n in levels.NUTRIENTS:
            lv = r.get(f"{n}_level")
            if isinstance(lv, str) and lv:
                edges.append(edge(dish, "has_level", schema.level_id(n, lv), "fndds", ref))
    return nodes, edges


def arab_level_edges(labels: pd.DataFrame, nutrients: pd.DataFrame,
                     dishes: pd.DataFrame) -> list[dict]:
    """Dish has_level edges of the Arab dishes from arab.label_values (never calculator_only)."""
    refs = {(r["dish_slug"], r["source"]): r["source_ref"]
            for r in nutrients[nutrients["use"] == "label"].to_dict("records")}
    book_no = dishes.set_index("dish_slug")["book_no"].to_dict()
    out = []
    for r in labels.to_dict("records"):
        for n in levels.NUTRIENTS:
            lv = levels.level_of(n, _num(r[n]))
            if lv is None:
                continue
            source = r[f"{n}_source"]
            ref = (f"calc_values book:{book_no.get(r['dish_slug'], '')}" if source == "calc"
                   else refs.get((r["dish_slug"], source), ""))
            out.append(edge(r["dish_id"], "has_level", schema.level_id(n, lv), source, ref,
                            split=r["split"]))
    return out


def dish_recipe(dish_row: dict, splits: dict) -> str:
    """The recipe the graph uses for a dish (rule 17): lu:<slug> (test) or book:<no> (train)."""
    slug = dish_row["dish_slug"]
    if slug in splits["test"]:
        return f"lu:{slug}"
    return f"book:{str(dish_row['book_no']).strip()}"


def arab_contains(dishes: pd.DataFrame, splits: dict, extracted: list[dict],
                  usda_links: pd.DataFrame) -> tuple[list[dict], int, list[str]]:
    """(edges, unlinked mentions, dishes without contains) for the 101 Arab dishes.

    One edge per (dish, ndb), from the line with the best link_score (first on a tie).
    A line with sub_recipe_book_no S is replaced by the linked ingredients of book:S. Links are
    matched by (recipe_id, line_no, mention): an LU list has every mention on line 1."""
    recipes = {r["recipe_id"]: r for r in extracted}
    links = {}
    for r in usda_links.fillna("").astype(str).to_dict("records"):
        links[(r["recipe_id"], str(int(float(r["line_no"]))), r["mention"].strip())] = r
    unlinked: set[tuple[str, str, str]] = set()

    def lines(rid: str, via: str, stack: tuple[str, ...]) -> Iterable[tuple[str, float, str, str]]:
        if rid in stack:
            raise ValueError(f"sub-recipe cycle: {' -> '.join(stack + (rid,))}")
        if rid not in recipes:
            raise ValueError(f"arab_extracted has no recipe {rid}")
        for ing in recipes[rid]["ingredients"]:
            line = str(ing["line_no"])
            sub = ing.get("sub_recipe_book_no")
            here = f"{rid} line {line}"
            if sub not in (None, ""):
                yield from lines(f"book:{str(sub).strip()}", f" via {here}{via}",
                                 stack + (rid,))
                continue
            mention = str(ing.get("mention", "")).strip()
            link = links.get((rid, line, mention))
            ndb = link["ndb"].strip() if link else ""
            if not ndb:
                unlinked.add((rid, line, mention))
                continue
            score = _num(link["link_score"])
            evidence = ing.get("evidence") or ing.get("mention") or link.get("mention", "")
            yield ndb, 1.0 if score is None else score, evidence, f"{here}{via}"

    out, without = [], []
    for d in dishes.to_dict("records"):
        slug = d["dish_slug"]
        split = "test" if slug in splits["test"] else "train" if slug in splits["train"] else ""
        if not split:
            continue
        best: dict[str, tuple[float, str, str]] = {}
        for ndb, score, evidence, ref in lines(dish_recipe(d, splits), "", ()):
            key = schema.ing_id(ndb)
            if key not in best or score > best[key][0]:
                best[key] = (score, evidence, ref)
        if not best:
            without.append(slug)
        for ing, (score, evidence, ref) in best.items():
            out.append(edge(d["dish_id"], "contains", ing, "llm", ref, score, "extracted",
                            evidence, split))
    return out, len(unlinked), sorted(without)


def allergen_edges(allergen_map: pd.DataFrame) -> list[dict]:
    """in_group edges (manual / verified) for the rows whose allergen is not ``none``."""
    out = []
    for r in allergen_map.to_dict("records"):
        a = str(r["allergen"]).strip()
        if a and a != "none":
            out.append(edge(schema.ing_id(r["ndb"]), "in_group", schema.allergen_id(a),
                            "manual", "allergen_map"))
    return out


def rule_edges(rules: pd.DataFrame) -> list[dict]:
    """limit_for / avoid_for edges (manual / verified), source_ref ``rules.csv <rule_id>``."""
    return [edge(schema.level_id(r["nutrient"], r["level"]), r["relation"],
                 schema.cond_id(r["condition"]), "manual", f"rules.csv {r['rule_id']}")
            for r in rules.to_dict("records")]


def ingredient_level_edges(ndbs: Iterable[str], usda_foods: pd.DataFrame | None) -> list[dict]:
    """has_level edges (usda / verified) of the ingredient nodes, salt from sodium."""
    if _empty(usda_foods):
        return []
    foods = usda_foods.assign(ndb=usda_foods["ndb"].map(lambda v: schema.ing_id(v)))
    foods = foods.drop_duplicates("ndb").set_index("ndb")
    out = []
    for ing in ndbs:
        if ing not in foods.index:
            continue
        r = foods.loc[ing]
        values = {"fat": _num(r["fat"]), "saturated_fat": _num(r["saturated_fat"]),
                  "sugars": _num(r["sugars"]),
                  "salt": levels.sodium_mg_to_salt_g(_num(r["sodium_mg"]))}
        for n in levels.NUTRIENTS:
            lv = levels.level_of(n, values[n])
            if lv is not None:
                out.append(edge(ing, "has_level", schema.level_id(n, lv), "usda",
                                ing.removeprefix("ing:")))
    return out


# ---------------------------------------------------------------- the whole graph


def build(inp: Inputs, log: Log = print) -> tuple[pd.DataFrame, pd.DataFrame, dict, list[str]]:
    """(nodes, edges, graph_stats, skipped). Raises ValueError if any row fails validate_edge,
    an edge id repeats, or an Arab ingredient has no allergen_map row (J18)."""
    skipped = list(inp.skipped)
    nodes = [{"node_id": d, "type": "dish", "name": n, "name_ar": a}
             for d, n, a in zip(inp.dishes["dish_id"], inp.dishes["name_en"],
                                inp.dishes["name_ar"], strict=True)]
    edges: list[dict] = []

    labels = arab.label_values(inp.calc_values, inp.nutrients, inp.splits)
    edges += arab_level_edges(labels, inp.nutrients, inp.dishes)
    if inp.calc_values is None:
        skipped.append("calc_values: training dishes have the book fat level only")

    unlinked, without = None, sorted(inp.dishes["dish_slug"])
    arab_ings: set[str] = set()
    if inp.extracted is None or _empty(inp.usda_links):
        skipped.append("arab_extracted / usda_links: no Arab contains edges")
    else:
        rows, unlinked, without = arab_contains(inp.dishes, inp.splits, inp.extracted,
                                                inp.usda_links)
        edges += rows
        arab_ings = {r["tail"] for r in rows}

    if _empty(inp.fndds_dishes):
        skipped.append("fndds_dishes: no FNDDS dishes")
    else:
        fn_nodes, fn_edges = fndds_edges(inp.fndds_dishes)
        nodes += fn_nodes
        edges += fn_edges

    if _empty(inp.allergen_map):
        skipped.append("allergen_map: no in_group edges")
        if arab_ings:
            raise ValueError("allergen_map.csv is empty but Arab dishes have ingredients (J18)")
    else:
        mapped = {schema.ing_id(n) for n in inp.allergen_map["ndb"]}
        missing = sorted(arab_ings - mapped)
        if missing:
            raise ValueError(f"{len(missing)} Arab ingredients have no allergen_map row, "
                             f"e.g. {missing[:10]} (J18)")
        edges += allergen_edges(inp.allergen_map)

    if _empty(inp.rules):
        skipped.append("rules: no limit_for / avoid_for edges")
    else:
        edges += rule_edges(inp.rules)

    ings = sorted({e["tail"] for e in edges if e["relation"] == "contains"}
                  | {e["head"] for e in edges if e["relation"] == "in_group"},
                  key=lambda s: int(s.split(":")[1]))
    if _empty(inp.usda_foods):
        skipped.append("usda_foods: no ingredient levels, ingredient names empty")
    edges += ingredient_level_edges(ings, inp.usda_foods)
    names = {}
    if not _empty(inp.usda_foods):
        names = {schema.ing_id(n): d for n, d in zip(inp.usda_foods["ndb"],
                                                     inp.usda_foods["description"], strict=True)}
    if not _empty(inp.allergen_map):
        for n, d in zip(inp.allergen_map["ndb"], inp.allergen_map["usda_description"],
                        strict=True):
            names.setdefault(schema.ing_id(n), d)
    nodes += [{"node_id": i, "type": "ing", "name": names.get(i, ""), "name_ar": ""}
              for i in ings]
    nodes += fixed_nodes(inp.aliases)

    nodes_df = pd.DataFrame(nodes, columns=list(schema.NODE_COLUMNS)).fillna("")
    edges_df = pd.DataFrame(edges, columns=list(schema.EDGE_COLUMNS))
    check(nodes_df, edges_df)
    stats = graph_stats(nodes_df, edges_df, unlinked, without)
    for s in skipped:
        log(f"skipped: {s}")
    return nodes_df, edges_df, stats, skipped


def check(nodes: pd.DataFrame, edges: pd.DataFrame) -> None:
    """Stop on any invalid row, repeated id or edge to a missing node."""
    problems = [(r["edge_id"], p) for r in edges.to_dict("records")
                for p in schema.validate_edge(r)]
    if problems:
        raise ValueError(f"{len(problems)} edge problems, e.g. {problems[:5]}")
    for name, col in (("node", nodes["node_id"]), ("edge", edges["edge_id"])):
        if col.duplicated().any():
            raise ValueError(f"repeated {name} ids, e.g. {col[col.duplicated()].tolist()[:5]}")
    known = set(nodes["node_id"])
    dangling = sorted((set(edges["head"]) | set(edges["tail"])) - known)
    if dangling:
        raise ValueError(f"{len(dangling)} edge ends are not nodes, e.g. {dangling[:5]}")


def graph_stats(nodes: pd.DataFrame, edges: pd.DataFrame, unlinked: int | None,
                without_contains: list[str]) -> dict:
    """results/graph/graph_stats.json (docs/DATA_CONTRACTS.md §5)."""
    by: dict = {}
    for (rel, src, status), n in Counter(zip(edges["relation"], edges["source"],
                                             edges["status"], strict=True)).items():
        by.setdefault(rel, {}).setdefault(src, {})[status] = n
    return {"nodes": dict(Counter(nodes["type"])), "edges": by,
            "unlinked_mentions": unlinked, "arab_dishes_without_contains": without_contains}


def read_extracted(file) -> list[dict]:
    """arab_extracted.jsonl -> list of recipe objects."""
    with open(file, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
