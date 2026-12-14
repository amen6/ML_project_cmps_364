"""Test set 2: new questions about the 30 test dishes, for a clean evaluation of v2.

Why: test set 1 was used to analyse v1's errors, so it informed the design of v2. Test set 2 is
made *before* v2 is run on it, from combinations test set 1 never asked, and is used once.

How (no person and no model picks a question, so nothing we know about v1's errors can bias it):

1. Every combination of the 30 test dishes with a nutrient (level), a condition (suitability),
   an allergen group (allergen) or both (two-constraint) that test set 1 did not ask.
2. References from the **sources**, with the definitions of test set 1 (``reference_*``
   functions; ``check_against_test1`` reproduces all 200 references of test set 1):
   level = UK cutoffs applied to the LU lab value (``foodkg.levels``); suitability = the rule
   table (``foodkg.verdict.condition_verdict``, rules.csv); allergen = the hand-made allergen
   table of the 30 dishes; two-constraint = both parts.
3. A random sample with a fixed seed, ``per_type`` questions per type, half English and half
   Arabic, no verdict above 60% of a type where the dishes allow it (as test set 1, D14).
4. Wording from new templates (not M2's training templates) with dish names from aliases.csv,
   picked at random.

Owner: Member 1 (on behalf of the team, D64). Script: scripts/14_make_test2.py.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Mapping, Sequence

import pandas as pd

from foodkg import levels, schema, verdict

ALLERGENS = ("celery", "crustaceans", "egg", "fish", "gluten", "milk", "molluscs", "mustard",
             "peanuts", "sesame", "soy", "tree_nuts")      # no sulphites or lupin (D12)
CONDITIONS = tuple(schema.CONDITIONS)

NUTRIENT = {"en": {"fat": "fat", "saturated_fat": "saturated fat", "sugars": "sugar",
                   "salt": "salt"},
            "ar": {"fat": "الدهون", "saturated_fat": "الدهون المشبعة", "sugars": "السكر",
                   "salt": "الملح"}}
PERSON = {"en": {"diabetes": "someone with diabetes",
                 "high_blood_pressure": "someone with high blood pressure",
                 "heart_disease": "someone with heart disease",
                 "kidney_disease": "someone with kidney disease",
                 "overweight": "an overweight person"},
          "ar": {"diabetes": "مريض السكري", "high_blood_pressure": "مريض ضغط الدم المرتفع",
                 "heart_disease": "مريض القلب", "kidney_disease": "مريض الكلى",
                 "overweight": "شخص يعاني من زيادة الوزن"}}
ALLERGEN = {"en": {"celery": "celery", "crustaceans": "shellfish", "egg": "eggs", "fish": "fish",
                   "gluten": "gluten", "milk": "milk", "molluscs": "molluscs",
                   "mustard": "mustard", "peanuts": "peanuts", "sesame": "sesame",
                   "soy": "soy", "tree_nuts": "tree nuts"},
            "ar": {"celery": "الكرفس", "crustaceans": "القشريات", "egg": "البيض",
                   "fish": "السمك", "gluten": "الغلوتين", "milk": "الحليب",
                   "molluscs": "الرخويات", "mustard": "الخردل", "peanuts": "الفول السوداني",
                   "sesame": "السمسم", "soy": "الصويا", "tree_nuts": "المكسرات"}}

TEMPLATES = {
    ("level", "en"): ("Would you say {dish} is high in {nutrient}?",
                      "Is {dish} low in {nutrient}?",
                      "What is the {nutrient} level of {dish}: low, medium or high?",
                      "Does {dish} have a lot of {nutrient}?"),
    ("level", "ar"): ("هل نسبة {nutrient} في {dish} عالية؟",
                      "هل نسبة {nutrient} في {dish} منخفضة؟",
                      "ما هي نسبة {nutrient} في {dish}: قليلة، متوسطة أم عالية؟",
                      "كيف تصنف كمية {nutrient} في {dish}؟"),
    ("suitability", "en"): ("Is {dish} a good choice for {person}?",
                            "Should {person} be careful with {dish}?",
                            "Can {person} eat {dish}?",
                            "Is {dish} suitable for {person}?"),
    ("suitability", "ar"): ("هل {dish} خيار جيد ل{person}؟",
                            "هل يمكن ل{person} أن يأكل {dish}؟",
                            "هل يجب على {person} أن يتجنب {dish}؟",
                            "هل يناسب {dish} {person}؟"),
    ("allergen", "en"): ("Does {dish} contain {allergen}?",
                         "I am allergic to {allergen}. Is there any in {dish}?",
                         "Would {dish} be a problem for someone allergic to {allergen}?",
                         "Is {dish} free of {allergen}?"),
    ("allergen", "ar"): ("هل يحتوي {dish} على {allergen}؟",
                         "عندي حساسية من {allergen}، هل يوجد منه في {dish}؟",
                         "هل {dish} خالٍ من {allergen}؟",
                         "هل في {dish} شيء من {allergen}؟"),
    ("two_constraint", "en"): ("Can {person} with an allergy to {allergen} eat {dish}?",
                               "Is {dish} safe for {person} who is also allergic to {allergen}?",
                               "Is {dish} OK for {person} who cannot eat {allergen}?"),
    ("two_constraint", "ar"): ("هل يمكن ل{person} وعنده حساسية من {allergen} أن يأكل {dish}؟",
                               "هل {dish} مناسب ل{person} ولديه حساسية من {allergen}؟",
                               "هل يستطيع {person} الذي لا يأكل {allergen} أن يتناول {dish}؟"),
}
SOURCE_LU = "F1000Res 2020;9:1254 Tab.3 (sugar, sodium); Nutrients 2021;13:2462 Tab.1 (fat, SFA)"


# --------------------------------------------------------------------------- references
def lu_levels(nutrients: pd.DataFrame, dishes: Sequence[str]) -> dict[str, dict[str, str]]:
    """{dish_slug: {nutrient: level}} from the LU lab values (source lu)."""
    out = {}
    lu = nutrients[nutrients["source"] == "lu"].set_index("dish_slug")
    for d in dishes:
        row = lu.loc[d]
        grams = {"fat": row["fat_g_100g"], "saturated_fat": row["saturated_fat_g_100g"],
                 "sugars": row["sugars_g_100g"]}
        grams = {k: float(v) if str(v).strip() else None for k, v in grams.items()}
        sodium = float(row["sodium_mg_100g"]) if str(row["sodium_mg_100g"]).strip() else None
        grams["salt"] = levels.sodium_mg_to_salt_g(sodium)
        out[d] = {n: levels.level_of(n, g) for n, g in grams.items()
                  if levels.level_of(n, g) is not None}
    return out


def reference_level(dish_levels: Mapping[str, str], nutrient: str) -> str:
    return verdict.level_verdict(dish_levels, nutrient)


def reference_condition(dish_levels: Mapping[str, str], rules: Sequence[Mapping],
                        condition: str) -> tuple[str, str]:
    """(verdict, reason): the worst rule of that condition that fires, as test set 1."""
    rows = [r for r in rules if r["condition"] == condition]
    v = verdict.condition_verdict(dish_levels, rows)
    fired = [f"{r['nutrient'].replace('_', ' ')}: {r['level']} → "
             f"{r['relation'].replace('_for', '')} ({r['rule_id']})"
             for r in rows if dish_levels.get(r["nutrient"]) == r["level"]]
    return v, "; ".join(fired) or "no rule for this condition fires"


def reference_allergen(table: pd.DataFrame, dish: str, allergen: str) -> tuple[str, str]:
    row = table[(table["dish_slug"] == dish) & (table["allergen"] == allergen)].iloc[0]
    return row["verdict"], (f"{allergen}: {row['verdict']}"
                            + (f" ({row['evidence']})" if row["evidence"] else ""))


def check_against_test1(test1: Sequence[Mapping], lv: Mapping, rules, table) -> list[str]:
    """Recompute every reference of test set 1; the qids where we differ (should be none)."""
    bad = []
    for q in test1:
        d = q["dish"].removeprefix("dish:arab:")
        cond = (q.get("condition") or "").removeprefix("cond:")
        alg = (q.get("allergen") or "").removeprefix("allergen:")
        if q["type"] == "level":
            want = reference_level(lv[d], q["nutrient"])
        elif q["type"] == "suitability":
            want = reference_condition(lv[d], rules, cond)[0]
        elif q["type"] == "allergen":
            want = reference_allergen(table, d, alg)[0]
        else:
            want = verdict.two_constraint_verdict(reference_condition(lv[d], rules, cond)[0],
                                                  reference_allergen(table, d, alg)[0])
        if not verdict.verdicts_match(want, q["reference_verdict"], q["type"]):
            bad.append(q["qid"])
    return bad


# --------------------------------------------------------------------------- sampling
def balanced_sample(items: list[dict], n: int, rng: random.Random, cap: float = 0.6
                    ) -> list[dict]:
    """Up to n items, no verdict above ``cap`` of the sample where the supply allows; the
    sample shrinks rather than break the cap."""
    by = {}
    for it in items:
        by.setdefault(it["reference_verdict"], []).append(it)
    for v in by.values():
        rng.shuffle(v)
    for size in range(n, 0, -1):
        limit = max(1, int(cap * size))
        if sum(min(len(v), limit) for v in by.values()) >= size:
            pool = [it for v in by.values() for it in v[:limit]]
            rng.shuffle(pool)
            return pool[:size]
    return []


def build(test1: Sequence[Mapping], nutrients: pd.DataFrame, rules: Sequence[Mapping],
          table: pd.DataFrame, aliases: pd.DataFrame, test_dishes: Sequence[str],
          per_type: int = 40, seed: int = 2026) -> list[dict]:
    """Test set 2 (module docstring)."""
    rng = random.Random(seed)
    lv = lu_levels(nutrients, test_dishes)
    asked = {(q["type"], q["dish"], q.get("nutrient"), q.get("condition"), q.get("allergen"))
             for q in test1}
    combos: dict[str, list[dict]] = {t: [] for t in verdict.QUESTION_TYPES}
    for d in test_dishes:
        dish = schema.dish_id(d)
        for n in levels.NUTRIENTS:
            if n in lv[d]:
                combos["level"].append({"dish": dish, "nutrient": n, "condition": None,
                                        "allergen": None,
                                        "reference_verdict": reference_level(lv[d], n)})
        for c in CONDITIONS:
            v, why = reference_condition(lv[d], rules, c)
            combos["suitability"].append({"dish": dish, "nutrient": None, "condition": c,
                                          "allergen": None, "reference_verdict": v, "why": why})
            for a in ALLERGENS:
                va, wa = reference_allergen(table, d, a)
                combos["two_constraint"].append({
                    "dish": dish, "nutrient": None, "condition": c, "allergen": a,
                    "reference_verdict": verdict.two_constraint_verdict(v, va),
                    "why": f"{why} | {wa}"})
        for a in ALLERGENS:
            va, wa = reference_allergen(table, d, a)
            combos["allergen"].append({"dish": dish, "nutrient": None, "condition": None,
                                       "allergen": a, "reference_verdict": va, "why": wa})
    names = {}
    for r in aliases.to_dict("records"):
        lang = "ar" if r["lang"] == "ar" else "en"
        names.setdefault(r["node_id"], {"en": [], "ar": []})[lang].append(r["alias"])
    out = []
    for qtype in verdict.QUESTION_TYPES:
        fresh = [c for c in combos[qtype]
                 if (qtype, c["dish"], c["nutrient"],
                     schema.cond_id(c["condition"]) if c["condition"] else None,
                     schema.allergen_id(c["allergen"]) if c["allergen"] else None) not in asked]
        if qtype == "two_constraint":            # keep the allergen part varied, as test set 1
            rng.shuffle(fresh)
        for i, c in enumerate(balanced_sample(fresh, per_type, rng)):
            lang = "en" if i % 2 == 0 else "ar"
            dish_name = rng.choice(names[c["dish"]][lang] or names[c["dish"]]["en"])
            text = rng.choice(TEMPLATES[(qtype, lang)]).format(
                dish=dish_name, nutrient=NUTRIENT[lang].get(c["nutrient"], ""),
                person=PERSON[lang].get(c["condition"], ""),
                allergen=ALLERGEN[lang].get(c["allergen"], ""))
            d = c["dish"].removeprefix("dish:arab:")
            if qtype == "level":
                why = (f"{c['nutrient'].replace('_', ' ')}: {c['reference_verdict']} "
                       f"(LU value, UK cutoffs {levels.CUTOFFS[c['nutrient']]})")
                source = SOURCE_LU
            else:
                why = c["why"]
                source = ("rules.csv; " + SOURCE_LU) if c["condition"] else ""
                if c["allergen"]:
                    source = (source + " | " if source else "") + f"allergen table ({d}, " \
                        f"{c['allergen']})"
            out.append({"question": text, "lang": lang, "type": qtype, "dish": c["dish"],
                        "nutrient": c["nutrient"],
                        "condition": schema.cond_id(c["condition"]) if c["condition"] else None,
                        "allergen": (schema.allergen_id(c["allergen"]) if c["allergen"]
                                     else None),
                        "reference_verdict": c["reference_verdict"], "reference_reason": why,
                        "reference_source": source, "gold_edge_ids": [], "missing": None})
    for i, q in enumerate(out, start=1):
        q["qid"] = f"t2_{i:03d}"
    return [{"qid": q.pop("qid"), **q} for q in out]


def summary(questions: Sequence[Mapping]) -> dict:
    return {"n": len(questions),
            "by_type": dict(Counter(q["type"] for q in questions)),
            "by_lang": dict(Counter(q["lang"] for q in questions)),
            "verdicts": {t: dict(Counter(q["reference_verdict"] for q in questions
                                         if q["type"] == t)) for t in verdict.QUESTION_TYPES}}


def to_jsonl(questions: Sequence[Mapping]) -> str:
    return "".join(json.dumps(q, ensure_ascii=False) + "\n" for q in questions)
