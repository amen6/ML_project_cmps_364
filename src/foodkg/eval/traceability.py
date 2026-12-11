"""Traceability: does the answer follow from the facts it cites?

Automatic check, on every answer (``check``):
1. every number in ``cited`` is the number of a fact the LLM was given;
2. ``foodkg.verdict`` applied to the **cited facts only** gives the stated verdict.

How the cited facts give a verdict (``derive``), the mirror of the gold paths:
    level        the cited level of the dish for the asked nutrient
    suitability  the worst cited rule that fires on a cited level of the dish; "fine" only when
                 the dish's level is cited for every nutrient that condition has a rule on, and
                 none of them fires
    allergen     a cited ingredient in the group -> contains (may contain if M1 predicted it);
                 only other ingredients cited -> does not contain; none cited -> I don't know
The facts are read from their sentences (``foodkg.graph.paths`` writes them), so the check needs
only the run file. It says whether an answer rests on its facts, not whether it is right.

LLM only has no facts: not applicable. Text RAG: only part 1, because its passages are free
text with no ids to derive a verdict from; people judge it on the rated sample.

Human check (playbook A18):
    python -m foodkg.eval.traceability --export sheet.csv
writes 200 blinded answers (50 random questions x the four systems, shuffled, ``t001``-``t200``)
with their raters for the sheet "P12 ratings", and the key to ``ratings_key`` on Drive. The
rated sheet (``item_id, rater, supported, notes``) comes back as ``ratings``; ``summarize``.

Owner: Member 4.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

from foodkg import verdict
from foodkg.config import load_config, path
from foodkg.levels import LEVELS, NUTRIENTS
from foodkg.systems.runs import load_questions, read_jsonl

# Who rates the four equal blocks of answers (t001-t050, ...), and who rates a few of each block a
# second time. Block 1 was Member 1's: Member 4 rates it on their behalf (docs/DECISIONS.md, D47),
# so the second raters were set again: nobody rates an answer twice.
FIRST_RATERS = ("M4", "M2", "M3", "M4")
SECOND_RATERS = ("M2", "M3", "M2", "M3")
SHEET_COLUMNS = ("item_id", "question", "answer", "reason", "cited facts", "rater", "supported",
                 "notes")
KEY_COLUMNS = ("item_id", "system", "qid")
RATING_COLUMNS = ("item_id", "rater", "supported", "notes")
SUPPORTED = ("yes", "partly", "no")

_NUTRIENT = "(" + "|".join(n.replace("_", " ") for n in NUTRIENTS) + ")"
_LEVEL = "(" + "|".join(LEVELS) + ")"
_FIRST = re.compile(rf" (?:has {_NUTRIENT}: {_LEVEL}|(contains|may contain)) ?")
_RULE = re.compile(
    rf"{_NUTRIENT}: {_LEVEL} (is a limit for|should be avoided with) (.+?)(?: \(predicted\))?\.$",
    re.IGNORECASE)
_GROUP = re.compile(r" is in the (.+?) group(?: \(predicted\))?\.$")
_RELATION = {"is a limit for": "limit_for", "should be avoided with": "avoid_for"}


def read_fact(fact: Mapping) -> dict:
    """What a graph fact says about the dish: ``{"level": (nutrient, level)}`` with
    ``"rule": {...}`` if the path goes on to one, or ``{"contains": True}`` with ``"group"``."""
    text = fact["text"]
    m = _FIRST.search(text)
    if not m:
        raise ValueError(f"not a sentence of foodkg.graph.paths: {text!r}")
    if m.group(3):
        group = _GROUP.search(text)
        return {"contains": True, "group": group.group(1) if group else None,
                "predicted": bool(fact["predicted"])}
    out = {"level": (m.group(1).replace(" ", "_"), m.group(2))}
    rule = _RULE.search(text)
    if rule:
        out["rule"] = {"nutrient": rule.group(1).lower().replace(" ", "_"),
                       "level": rule.group(2).lower(), "relation": _RELATION[rule.group(3)],
                       "condition": rule.group(4)}
    return out


def _condition(facts: list[dict], condition: str, rules: Sequence[Mapping]) -> str:
    levels = dict(f["level"] for f in facts if "level" in f)
    name = condition.replace("_", " ")
    cited = [f["rule"] for f in facts if "rule" in f and f["rule"]["condition"] == name]
    if cited:
        v = verdict.condition_verdict(levels, cited)
        if v != "fine":
            return v
    v = verdict.condition_verdict(levels, [r for r in rules if r["condition"] == condition])
    return v if v == "fine" else verdict.UNKNOWN      # a rule fires but its fact is not cited


def _allergen(facts: list[dict], allergen: str) -> str:
    found = [f for f in facts if f.get("contains")]
    hits = [f for f in found if f["group"] == allergen.replace("_", " ")]
    return verdict.allergen_verdict(
        has_ingredient_data=bool(hits) or any(not f["predicted"] for f in found),
        sourced_hit=any(not f["predicted"] for f in hits),
        predicted_hit=any(f["predicted"] for f in hits),
    )


def derive(question: Mapping, cited: Sequence[Mapping], rules: Sequence[Mapping]) -> str:
    """The verdict the cited graph facts give for ``question`` (module docstring)."""
    facts = [read_fact(f) for f in cited]
    qtype = question["type"]
    if qtype == "level":
        return verdict.level_verdict(dict(f["level"] for f in facts if "level" in f),
                                     question["nutrient"])
    if qtype == "suitability":
        return _condition(facts, question["condition"].removeprefix("cond:"), rules)
    if qtype == "allergen":
        return _allergen(facts, question["allergen"].removeprefix("allergen:"))
    return verdict.two_constraint_verdict(
        _condition(facts, question["condition"].removeprefix("cond:"), rules),
        _allergen(facts, question["allergen"].removeprefix("allergen:")))


def numbers_ok(line: Mapping) -> bool:
    """Every number the LLM wrote in ``cited`` is a fact it was given. Read from the raw
    output: the ``cited`` of the run file has the wrong numbers already taken out."""
    if not line["parse_ok"]:
        return False
    raw = json.loads(line["raw_output"])["cited"]
    raw = raw if isinstance(raw, list) else [raw]
    raw = [int(c) if isinstance(c, float) and c.is_integer() else c for c in raw]
    given = {str(f["n"]) for f in line["facts"]}
    return all(str(c).strip().strip("[]") in given for c in raw)


def check(line: Mapping, question: Mapping, rules: Sequence[Mapping]) -> dict:
    """``{"numbers_ok", "supported"}``; ``supported`` is None for text passages."""
    if any("passage_id" in f for f in line["facts"]):
        return {"numbers_ok": numbers_ok(line), "supported": None}
    if not line["parse_ok"]:
        return {"numbers_ok": False, "supported": False}
    cited = [f for f in line["facts"] if f["n"] in line["cited"]]
    derived = derive(question, cited, rules)
    stated = line["verdict"]
    if question["type"] == "two_constraint" and verdict.normalize(stated) == verdict.UNKNOWN:
        stated = verdict.two_constraint_verdict(verdict.UNKNOWN, verdict.UNKNOWN)
    ok = numbers_ok(line)
    return {"numbers_ok": ok,
            "supported": ok and verdict.verdicts_match(stated, derived, question["type"])}


# --------------------------------------------------------------------------- human ratings


def export(
    runs: Mapping[str, Sequence[Mapping]], questions: Sequence[Mapping], *, per_system: int,
    ratings_per_member: int, seed: int = 0,
) -> tuple[list[dict], list[dict]]:
    """(sheet rows, key rows). Each block has an equal share of the answers, rated once by its
    first rater; ``ratings_per_member`` minus that share of them are rated a second time."""
    rng = random.Random(seed)
    chosen = rng.sample(sorted(q["qid"] for q in questions), per_system)
    text = {q["qid"]: q["question"] for q in questions}
    lines = {s: {x["qid"]: x for x in run} for s, run in runs.items()}
    items = [(s, qid) for s in sorted(runs) for qid in chosen]
    rng.shuffle(items)
    first, rest = divmod(len(items), len(FIRST_RATERS))
    if rest or ratings_per_member < first:
        raise ValueError(f"{len(items)} answers do not fit {len(FIRST_RATERS)} blocks with "
                         f"{ratings_per_member} ratings each")
    sheet, key = [], []
    for i, (system, qid) in enumerate(items):
        x = lines[system][qid]
        cited = [f["text"] for f in x["facts"] if f["n"] in x["cited"]]
        sheet.append({
            "item_id": f"t{i + 1:03d}", "question": text[qid],
            "answer": x["verdict"] or "(no readable answer)", "reason": x["reason"],
            "cited facts": "\n".join(cited) or "(none)", "rater": FIRST_RATERS[i // first],
            "supported": "", "notes": ""})
        key.append({"item_id": f"t{i + 1:03d}", "system": system, "qid": qid})
    for block, rater in enumerate(SECOND_RATERS):
        for row in rng.sample(sheet[block * first:][:first], ratings_per_member - first):
            sheet.append({**row, "rater": rater})
    return sorted(sheet, key=lambda r: (r["rater"], r["item_id"])), key


def summarize(ratings: Sequence[Mapping], key: Sequence[Mapping]) -> dict:
    """``{"by_system": {system: {"n", "yes", "partly", "no"}}, "double": {...}}``.

    An answer rated twice counts once, with the rating of the first rater of its block
    (``FIRST_RATERS``); the pair goes into the agreement.
    """
    system = {k["item_id"]: k["system"] for k in key}
    share = len(key) // len(FIRST_RATERS)
    by_item: dict[str, dict[str, str]] = {}
    for r in ratings:
        value = r["supported"].strip().lower()
        if (r["item_id"] not in system or value not in SUPPORTED
                or r["rater"] not in FIRST_RATERS + SECOND_RATERS):
            raise ValueError(f"bad rating row: {dict(r)}")
        given = by_item.setdefault(r["item_id"], {})
        if r["rater"] in given:
            raise ValueError(f"{r['rater']} rated {r['item_id']} twice")
        given[r["rater"]] = value
    out = {s: {"n": 0, **dict.fromkeys(SUPPORTED, 0)} for s in sorted(set(system.values()))}
    pairs = []
    for item, given in sorted(by_item.items()):
        owner = FIRST_RATERS[(int(item[1:]) - 1) // share]
        if owner not in given:
            raise ValueError(f"{item} has no rating by {owner}")
        out[system[item]]["n"] += 1
        out[system[item]][given[owner]] += 1
        pairs += [(given[owner], v) for rater, v in sorted(given.items()) if rater != owner]
    return {"by_system": out, "double": agreement(pairs)}


def agreement(pairs: Sequence[tuple[str, str]]) -> dict:
    """Share of equal ratings and Cohen's kappa (None when kappa is undefined)."""
    if not pairs:
        return {"n": 0, "agree": None, "kappa": None}
    from sklearn.metrics import cohen_kappa_score

    a, b = zip(*pairs, strict=True)
    kappa = None if len(set(a) | set(b)) == 1 else float(cohen_kappa_score(a, b))
    return {"n": len(pairs), "agree": sum(x == y for x, y in pairs) / len(pairs), "kappa": kappa}


def _write_csv(file: Path, columns: Sequence[str], rows: Sequence[Mapping]) -> None:
    with open(file, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, columns)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--export", type=Path, required=True, metavar="SHEET.csv")
    args = parser.parse_args()
    cfg = load_config("eval")
    key_file = path("ratings_key", mkdir=True)
    if key_file.exists():
        raise SystemExit(f"{key_file} exists: a new export would not fit the ratings already "
                         "given. Move it away first if nobody has rated yet.")
    runs = {s: read_jsonl(path("run_file", system=s, seed=cfg["primary_seed"]))
            for s in cfg["systems"]}
    sheet, key = export(
        runs, load_questions("test"), per_system=cfg["traceability"]["human_sample_per_system"],
        ratings_per_member=cfg["traceability"]["ratings_per_member"], seed=args.seed)
    _write_csv(args.export, SHEET_COLUMNS, sheet)
    _write_csv(key_file, KEY_COLUMNS, key)
    print(f"wrote {args.export}: {len(sheet)} rows ({len(key)} answers)")
    print(f"wrote {key_file}: {len(key)} rows (do not share it with the raters)")


if __name__ == "__main__":
    main()
