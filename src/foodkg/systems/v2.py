"""v2: the same retrieval, but the verdict is decided by the rule table from the graph facts.

Why (D65): v1's error analysis showed the language model misreading facts it was given ("is a
limit for" read as "within the limit"; 84% of v1's wrong answers). v2 keeps linking, the graph
and M2's top-k facts, and replaces the language model's verdict by the verdict the facts give
under the phase-1 rule table (``foodkg.eval.traceability.derive``, the function behind the
"verdict follows from the cited facts" check). The reason is written from the facts used.

Four switches, chosen on the validation set only (``scripts/15_v2.py --choose``):
    graph            "repaired" (M1's repair) or "v0"
    ranker           "stage1" or "stage2" (M2)
    arabic_variants  add, for every Arabic alias of every dish, its forms with and without the
                     article ال on each word (a general spelling fix, not per question)
    complete_facts   besides the top k, a condition part also sees every level (and rule) path
                     of the dish, an allergen part every ingredient path: "does not contain"
                     can only follow from the whole ingredient list, "fine" from all levels

Owner: Member 1 (D65). Tests: tests/test_v2.py.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import pandas as pd

from foodkg import verdict
from foodkg.eval.traceability import derive, read_fact
from foodkg.qa.retrieve import link_and_candidates

NEEDS = {"level": ("nutrient",), "suitability": ("condition",), "allergen": ("allergen",),
         "two_constraint": ("condition", "allergen")}
ARTICLE = "ال"


@dataclass(frozen=True)
class Config:
    graph: str = "repaired"
    ranker: str = "stage2"
    arabic_variants: bool = False
    complete_facts: bool = False
    ranked: bool = True        # False: every candidate fact, no retriever (comparison, D67)

    def name(self) -> str:
        return (f"{self.graph}/{self.ranker}/arabic={'on' if self.arabic_variants else 'off'}"
                f"/complete={'on' if self.complete_facts else 'off'}"
                + ("" if self.ranked else "/no ranking"))


def _toggle(word: str, with_article: bool) -> str:
    bare = word[len(ARTICLE):] if word.startswith(ARTICLE) and len(word) > 3 else word
    return ARTICLE + bare if with_article else bare


def arabic_variants(aliases: pd.DataFrame) -> pd.DataFrame:
    """The alias table plus, for every Arabic alias, three forms: no word with ال, every word
    but the first with ال, and every word with ال. Same node, lang "ar"."""
    extra = []
    for r in aliases[aliases["lang"] == "ar"].to_dict("records"):
        words = str(r["alias"]).split()
        if not words:
            continue
        forms = {" ".join(_toggle(w, False) for w in words),
                 " ".join([_toggle(words[0], False)] + [_toggle(w, True) for w in words[1:]]),
                 " ".join(_toggle(w, True) for w in words)}
        extra += [{**r, "alias": f} for f in forms if f != r["alias"]]
    out = pd.concat([aliases, pd.DataFrame(extra, columns=aliases.columns)], ignore_index=True)
    return out.drop_duplicates(["node_id", "alias"]).reset_index(drop=True)


def _reads(fact: Mapping) -> dict | None:
    try:
        return read_fact(fact)
    except ValueError:
        return None


def _decides(fact: Mapping, q: Mapping, rules: Sequence[Mapping] = (),
             condition_part: str = "", allergen_part: str = "") -> bool:
    """Does the verdict rest on this fact (so the answer cites it)? As the gold facts
    (foodkg.graph.paths): a level question its level; a condition part the rules that fire, or,
    when it is "fine", the dish's levels of every nutrient that condition's rules look at; an
    allergen part the ingredients in the group, or, when it is "does not contain", every
    sourced ingredient (the whole list)."""
    f = _reads(fact)
    if f is None:
        return False
    if "contains" in f:
        if not q.get("allergen"):
            return False
        if f["group"] == q["allergen"].split(":")[1].replace("_", " "):
            return True
        return (verdict.normalize(allergen_part) == "does not contain"
                and not f.get("predicted", False))
    if "rule" in f:
        return bool(q.get("condition")) and f["rule"]["condition"] == q["condition"].split(
            ":")[1].replace("_", " ")
    if q["type"] == "level":
        return f["level"][0] == q.get("nutrient")
    if q.get("condition") and verdict.normalize(condition_part) == "fine":
        name = q["condition"].split(":")[1]
        return f["level"][0] in {r["nutrient"] for r in rules if r["condition"] == name}
    return False


def answer(question: Mapping, graph, ranker, rules: Sequence[Mapping], aliases: pd.DataFrame,
           cfg: Config, k: int = 5) -> dict:
    """One question -> {verdict, reason, cited, facts}. ``question`` needs "question" and
    "type" (every system is told the type); the rest comes from linking the text."""
    entities, candidates = link_and_candidates(question["question"], graph, aliases)
    if cfg.ranked:
        ranked = ranker.rank(question["question"], candidates) if candidates else []
        facts = [p for p, _ in ranked[:k]]
    else:
        facts = list(candidates)
    qtype = question["type"]
    if cfg.complete_facts:
        want = set()
        if qtype in ("suitability", "two_constraint"):
            want.add("level")
        if qtype in ("allergen", "two_constraint"):
            want.add("contains")
        seen = {p["path_id"] for p in facts}
        facts += [p for p in candidates
                  if p["path_id"] not in seen and want & set(_reads(p) or {})]
    q = {"type": qtype, "nutrient": entities.get("nutrient"),
         "condition": entities.get("condition"), "allergen": entities.get("allergen")}
    if not facts or any(not q[n] for n in NEEDS[qtype]):
        v = verdict.UNKNOWN
    else:
        try:
            v = derive(q, facts, rules)
        except (ValueError, KeyError):
            v = verdict.UNKNOWN
    if qtype == "two_constraint" and verdict.normalize(v) == verdict.normalize(verdict.UNKNOWN):
        v = verdict.two_constraint_verdict(verdict.UNKNOWN, verdict.UNKNOWN)
    parts = (verdict.split_two_constraint(v) if qtype == "two_constraint" else
             (v, "") if qtype == "suitability" else ("", v))
    cited = [n for n, f in enumerate(facts, start=1)
             if _decides(f, q, rules, parts[0], parts[1])] if facts else []
    used = " ".join(facts[n - 1]["text"] for n in cited)
    reason = f"{used} So: {v}." if used else f"The graph facts do not decide this: {v}."
    return {"verdict": v, "reason": reason, "cited": cited, "facts": facts}


def run_lines(questions: Sequence[Mapping], graph, ranker, rules, aliases, cfg: Config, *,
              system: str, seed: int, k: int = 5) -> list[dict]:
    """Run-file lines (DATA_CONTRACTS §8), like every other system's. Without ranking (every
    candidate of the dish, up to 300) only the cited facts are kept, renumbered, so the file
    stays small; the verdict is the same."""
    out = []
    for q in questions:
        a = answer(q, graph, ranker, rules, aliases, cfg, k)
        if not cfg.ranked:
            a = {**a, "facts": [a["facts"][n - 1] for n in a["cited"]],
                 "cited": list(range(1, len(a["cited"]) + 1))}
        given = [{"n": n, "edge_ids": list(f["edge_ids"]), "text": f["text"],
                  "predicted": bool(f.get("predicted", False))}
                 for n, f in enumerate(a["facts"], start=1)]
        raw = json.dumps({"verdict": a["verdict"], "reason": a["reason"], "cited": a["cited"]},
                         ensure_ascii=False)
        out.append({"qid": q["qid"], "system": system, "seed": seed, "verdict": a["verdict"],
                    "reason": a["reason"], "cited": a["cited"], "facts": given,
                    "raw_output": raw, "parse_ok": True})
    return out
