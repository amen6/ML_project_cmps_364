"""The rule-reader comparison (D67): every system reads its facts with the same rule table.

v2 replaced the language model's verdict by the rule table. To compare v2 fairly, the other
systems get the same reader, so a row differs from another in one thing only:

    rules_text_top5            text RAG's 5 passages (same index, same search)
    rules_text_dish            every passage of the linked dish (its table row and ingredients)
    rules_graph_untrained_top5 graph facts, top 5 by the untrained encoder
    rules_graph_m2_top5        graph facts, top 5 by M2 (stage 1 + 2)
    rules_graph_dish           every candidate fact of the linked dish, no ranking
    ours_v2                    M2's top 5 + complete facts (foodkg.systems.v2, D65)

Graph systems use the graph v2 chose on validation (v0). Every system links the question with
the same linker. The text reader takes the numbers of the dish's table-row passage ("X has 5 g
fat, 2.4 g saturated fat, ... per 100 g."), turns them into levels with the UK cutoffs, applies
the rule table, and reads the dish's ingredient passage with the allergen-group words of the
verdict guide (§4, all 12 groups): the same logic the graph's facts go through. Our passages are
generated from the same tables in fixed sentences, so this is a best case for text.

Owner: Member 1 (D67). Tests: tests/test_rule_readers.py.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence

from foodkg import levels, verdict
from foodkg.eval.valset import GROUP_WORDS
from foodkg.qa.link import link

TEXT_GROUP_WORDS = {
    **GROUP_WORDS,
    "celery": ("celery", "celeriac"),
    "mustard": ("mustard",),
    "soy": ("soy", "soya", "soybean"),
    "peanuts": ("peanut",),
    "crustaceans": ("shrimp", "prawn", "crab", "lobster", "crayfish"),
    "molluscs": ("squid", "octopus", "mussel", "clam", "oyster", "calamari"),
}
_NUMBERS = {"saturated_fat": re.compile(r"([\d.]+) g saturated fat"),
            "fat": re.compile(r"([\d.]+) g fat\b"),
            "sugars": re.compile(r"([\d.]+) g sugars"),
            "salt": re.compile(r"([\d.]+) mg sodium")}


def table_levels(text: str) -> dict[str, str]:
    """{nutrient: level} from a table-row passage; a nutrient it does not print is missing."""
    out = {}
    for nutrient, pattern in _NUMBERS.items():
        m = pattern.search(text)
        if m:
            value = float(m.group(1))
            grams = levels.sodium_mg_to_salt_g(value) if nutrient == "salt" else value
            out[nutrient] = levels.level_of(nutrient, grams)
    return out


def has_group(text: str, group: str) -> bool:
    low = text.lower()
    return any(re.search(r"\b" + re.escape(w), low) for w in TEXT_GROUP_WORDS[group])


def text_verdict(qtype: str, entities: Mapping, passages: Sequence[Mapping],
                 rules: Sequence[Mapping]) -> tuple[str, list[int]]:
    """(verdict, numbers of the passages used) from the passages of the linked dish."""
    slug = (entities.get("dish") or "").removeprefix("dish:arab:")
    lv, recipe, used = {}, None, []
    for n, p in enumerate(passages, start=1):
        if p.get("passage_id") == f"p_tbl_{slug}":
            lv, _ = table_levels(p["text"]), used.append(n)
        elif p.get("passage_id") == f"p_rec_{slug}":
            recipe, _ = p["text"], used.append(n)
    unknown = verdict.UNKNOWN

    def condition() -> str:
        c = (entities.get("condition") or "").removeprefix("cond:")
        if not lv or not c:
            return unknown
        return verdict.condition_verdict(lv, [r for r in rules if r["condition"] == c])

    def allergen() -> str:
        g = (entities.get("allergen") or "").removeprefix("allergen:")
        if recipe is None or g not in TEXT_GROUP_WORDS:
            return unknown
        return "contains" if has_group(recipe, g) else "does not contain"

    if qtype == "level":
        v = lv.get(entities.get("nutrient") or "") or unknown
    elif qtype == "suitability":
        v = condition()
    elif qtype == "allergen":
        v = allergen()
    else:
        v = verdict.two_constraint_verdict(condition(), allergen())
    return v, used


def text_lines(questions: Sequence[Mapping], passages_of, aliases, rules, *, system: str,
               seed: int = 0, fuzzy_threshold: int = 90) -> list[dict]:
    """Run-file lines of a text system with the rule reader. ``passages_of(question, entities)``
    gives the passages the system reads (the top 5 of the index, or every passage of the
    dish)."""
    out = []
    for q in questions:
        ent = link(q["question"], aliases, fuzzy_threshold=fuzzy_threshold)
        given = passages_of(q, ent)
        v, used = text_verdict(q["type"], ent, given, rules)
        reason = " ".join(given[n - 1]["text"] for n in used) or "No passage of the dish."
        raw = json.dumps({"verdict": v, "reason": reason, "cited": used}, ensure_ascii=False)
        out.append({"qid": q["qid"], "system": system, "seed": seed, "verdict": v,
                    "reason": reason, "cited": used,
                    "facts": [{"n": n, "edge_ids": [], "text": p["text"], "predicted": False,
                               "passage_id": p.get("passage_id", "")}
                              for n, p in enumerate(given, start=1)],
                    "raw_output": raw, "parse_ok": True})
    return out
