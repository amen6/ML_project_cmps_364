"""The validation set for choosing v2 (D65): questions about the 71 training dishes only.

No test dish, no test question: v2's four switches are chosen here, never on a test set.
References from the sources, not from our extraction:
    level        the dish's level edges of source aub (book fat) or calc (our calculator), as
                 its training labels
    suitability  the rule table on those levels (``foodkg.verdict.condition_verdict``)
    allergen     the book recipe text (sub-recipes expanded) read with the keywords of the
                 verdict guide's group table (VERDICT_GUIDE §4, D11): "contains" if a line names
                 a food of the group, else "does not contain"; only groups no spice mix can
                 hide (gluten, milk, egg, fish, sesame, tree nuts)
Wording: templates of their own (neither M2's nor test set 2's).

Owner: Member 1 (D65). Script: scripts/15_v2.py --make-val.
"""

from __future__ import annotations

import random
import re
from collections.abc import Mapping, Sequence

import pandas as pd

from foodkg import levels, schema, verdict
from foodkg.eval.testset2 import ALLERGEN, NUTRIENT, PERSON, balanced_sample

GROUP_WORDS = {
    "gluten": ("flour", "bread", "burghol", "burghul", "bulgur", "semolina", "smeed", "wheat",
               "freekeh", "vermicelli", "shairieh", "macaroni", "pasta", "noodle", "dough",
               "kishk", "barley", "oat", "rye", "biscuit", "crumb", "kaak", "pita", "pitta"),
    "milk": ("milk", "butter", "ghee", "samneh", "laban", "yoghurt", "yogurt", "labneh",
             "cheese", "cream", "kishk", "akkawi", "halloumi"),
    "egg": ("egg",),
    "fish": ("fish", "sea bass", "tuna", "sardine", "anchov", "mullet", "sultan ibrahim"),
    "sesame": ("tahini", "tehineh", "tahina", "sesame", "halawa"),
    "tree_nuts": ("almond", "walnut", "pistachio", "cashew", "hazelnut", "pecan", "macadamia",
                  "brazil nut"),
}
TEMPLATES = {
    ("level", "en"): ("Is the {nutrient} in {dish} high?", "How would you rate {dish} for "
                      "{nutrient}?", "Tell me the {nutrient} level of {dish}."),
    ("level", "ar"): ("ما مستوى {nutrient} في {dish}؟", "هل كمية {nutrient} في {dish} كبيرة؟"),
    ("suitability", "en"): ("Is {dish} okay for {person}?", "Would you recommend {dish} to "
                            "{person}?"),
    ("suitability", "ar"): ("هل يصلح {dish} ل{person}؟", "هل ينصح ب{dish} ل{person}؟"),
    ("allergen", "en"): ("Is there {allergen} in {dish}?", "Can {dish} cause a reaction in "
                         "someone allergic to {allergen}?"),
    ("allergen", "ar"): ("هل يدخل {allergen} في {dish}؟", "هل يسبب {dish} مشكلة لمن عنده "
                         "حساسية من {allergen}؟"),
    ("two_constraint", "en"): ("Is {dish} fine for {person} who is allergic to {allergen}?",),
    ("two_constraint", "ar"): ("هل يصلح {dish} ل{person} عنده حساسية من {allergen}؟",),
}


def recipe_text(recipes: pd.DataFrame, book_no: str, seen: frozenset = frozenset()) -> str:
    """Every ingredient line of a book recipe, with its sub-recipes expanded."""
    rows = recipes[recipes["book_no"].astype(str) == str(book_no)]
    parts = []
    for r in rows.to_dict("records"):
        parts.append(str(r["ingredient_text"]))
        sub = str(r.get("sub_recipe_book_no") or "").strip()
        if sub and sub not in seen:
            parts.append(recipe_text(recipes, sub, seen | {str(book_no)}))
    return " ; ".join(parts)


def contains_group(text: str, group: str) -> bool:
    low = text.lower()
    return any(re.search(r"\b" + re.escape(w), low) for w in GROUP_WORDS[group])


def training_levels(graph, train: Sequence[str]) -> dict[str, dict[str, str]]:
    """{slug: {nutrient: level}} from the level edges of source aub or calc."""
    e = graph.edges
    e = e[(e["relation"] == "has_level") & e["source"].isin(["aub", "calc"])]
    out: dict[str, dict[str, str]] = {s: {} for s in train}
    for r in e.to_dict("records"):
        slug = r["head"].removeprefix("dish:arab:")
        if slug in out:
            _, nutrient, lv = r["tail"].split(":")
            out[slug][nutrient] = lv
    return out


def build(graph, rules: Sequence[Mapping], recipes: pd.DataFrame, dishes: pd.DataFrame,
          aliases: pd.DataFrame, train: Sequence[str], per_type: int = 40,
          seed: int = 365) -> list[dict]:
    rng = random.Random(seed)
    lv = training_levels(graph, train)
    book = dishes.set_index("dish_slug")["book_no"].astype(str).to_dict()
    combos: dict[str, list[dict]] = {t: [] for t in verdict.QUESTION_TYPES}
    for d in train:
        dish = schema.dish_id(d)
        text = recipe_text(recipes, book[d]) if book.get(d, "").strip() else ""
        alg = {g: ("contains" if contains_group(text, g) else "does not contain")
               for g in GROUP_WORDS} if text else {}
        for n in levels.NUTRIENTS:
            if n in lv[d]:
                combos["level"].append({"dish": dish, "nutrient": n, "condition": None,
                                        "allergen": None, "reference_verdict": lv[d][n]})
        for c in schema.CONDITIONS:
            v = verdict.condition_verdict(lv[d], [r for r in rules if r["condition"] == c])
            if v == verdict.UNKNOWN:
                continue                       # a data gap, not a question worth asking
            combos["suitability"].append({"dish": dish, "nutrient": None, "condition": c,
                                          "allergen": None, "reference_verdict": v})
            for g, va in alg.items():
                combos["two_constraint"].append({
                    "dish": dish, "nutrient": None, "condition": c, "allergen": g,
                    "reference_verdict": verdict.two_constraint_verdict(v, va)})
        for g, va in alg.items():
            combos["allergen"].append({"dish": dish, "nutrient": None, "condition": None,
                                       "allergen": g, "reference_verdict": va})
    names: dict[str, dict[str, list[str]]] = {}
    for r in aliases.to_dict("records"):
        names.setdefault(r["node_id"], {"en": [], "ar": []})[
            "ar" if r["lang"] == "ar" else "en"].append(r["alias"])
    out = []
    for qtype in verdict.QUESTION_TYPES:
        for i, c in enumerate(balanced_sample(combos[qtype], per_type, rng)):
            lang = "en" if i % 2 == 0 else "ar"
            pool = names.get(c["dish"], {"en": [], "ar": []})
            name = rng.choice(pool[lang] or pool["en"])
            text = rng.choice(TEMPLATES[(qtype, lang)]).format(
                dish=name, nutrient=NUTRIENT[lang].get(c["nutrient"], ""),
                person=PERSON[lang].get(c["condition"], ""),
                allergen=ALLERGEN[lang].get(c["allergen"], ""))
            out.append({"qid": f"v_{len(out) + 1:03d}", "question": text, "lang": lang,
                        "type": qtype, "dish": c["dish"], "nutrient": c["nutrient"],
                        "condition": schema.cond_id(c["condition"]) if c["condition"] else None,
                        "allergen": (schema.allergen_id(c["allergen"]) if c["allergen"]
                                     else None),
                        "reference_verdict": c["reference_verdict"]})
    return out
