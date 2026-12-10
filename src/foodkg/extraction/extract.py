"""LLM ingredient extraction from the Arab recipes (playbook J13) -> arab_extracted records.

    recipes = recipes_from_sheet(arab_recipes, names)   # 124: book:<no> and lu:<slug>
    records = run(recipes)                              # one arab_extracted record per recipe

A record (docs/DATA_CONTRACTS.md §4, ``arab_extracted``)::

    {"recipe_id": "book:72", "recipe_source": "aub_book", "dish_slug": "kousa_mihshi",
     "recipe_ref": "AUB 1970 Sec. IVa no. 72", "prompt_version": "v1",
     "ingredients": [{"mention": "squash", "line_no": 1, "grams": 1000, "optional": false,
                      "sub_recipe_book_no": null, "evidence": "Squash"}, ...]}

Book recipes: one entry per printed line. ``line_no`` and ``grams`` come from the sheet, never
from the LLM; a line that calls another book recipe (``sub_recipe_book_no``) is built in code and
not sent to the LLM. LU lists: the LLM splits the text; every mention is on line 1, grams null.

Every call goes through ``foodkg.llm`` (temperature 0, disk cache). A record with problems
(evidence not in the text, empty mention, book line missing or extra) is retried once with the
problems listed; if it is still wrong it is KEPT as it is and logged: nobody fixes LLM output by
hand, because M1 is evaluated on catching these errors (LEAKAGE rule 13). Owner: Member 1.
"""

from __future__ import annotations

import re
from collections.abc import Callable

import pandas as pd

from foodkg import llm
from foodkg.extraction import prompt

# A recipe's JSON can be long (an LU list has up to ~25 ingredients with evidence quotes), far
# above configs/llm.yaml's max_new_tokens (200, sized for answers). [ours]
MAX_NEW_TOKENS = 1536

Log = Callable[[str], None]


def recipe_id(recipe_source: str, book_no: str, dish_slug: str) -> str:
    """book:<book_no> for a book recipe, lu:<dish_slug> for an LU list."""
    if recipe_source == "aub_book":
        return f"book:{str(book_no).strip()}"
    if recipe_source == "lu_table1":
        return f"lu:{dish_slug.strip()}"
    raise ValueError(f"unknown recipe_source {recipe_source!r}")


def _grams(value: str) -> int | float | None:
    value = str(value).strip()
    if not value:
        return None
    g = float(value)
    return int(g) if g.is_integer() else g


def recipes_from_sheet(arab_recipes: pd.DataFrame,
                       names: dict[str, str] | None = None) -> list[dict]:
    """Group the sheet rows (read with dtype=str) into recipes, in sheet order.

    Each recipe: recipe_id, dish_slug, recipe_source, recipe_ref, name (for the prompt: from
    ``names`` by recipe_id, else the dish slug or the recipe id), lines (line_no int, grams,
    ingredient_text, sub_recipe_book_no or None), and for an LU list ``text`` (its one line).
    """
    names = names or {}
    df = arab_recipes.fillna("").astype(str)
    out: dict[str, dict] = {}
    for r in df.to_dict("records"):
        rid = recipe_id(r["recipe_source"], r["book_no"], r["dish_slug"])
        rec = out.setdefault(rid, {
            "recipe_id": rid, "dish_slug": r["dish_slug"].strip(),
            "recipe_source": r["recipe_source"], "recipe_ref": r["recipe_ref"].strip(),
            "name": names.get(rid) or r["dish_slug"].strip().replace("_", " ") or rid,
            "lines": [],
        })
        sub = r.get("sub_recipe_book_no", "").strip()
        rec["lines"].append({
            "line_no": int(float(r["line_no"])), "grams": _grams(r["grams"]),
            "ingredient_text": r["ingredient_text"].strip(), "sub_recipe_book_no": sub or None,
        })
    for rec in out.values():
        rec["lines"].sort(key=lambda ln: ln["line_no"])
        if rec["recipe_source"] == "lu_table1":
            rec["text"] = " ".join(ln["ingredient_text"] for ln in rec["lines"])
    return list(out.values())


def prompt_for(recipe: dict) -> str | None:
    """The LLM prompt of a recipe; None for a book recipe whose lines are all sub-recipes."""
    if recipe["recipe_source"] == "lu_table1":
        return prompt.lu_prompt(recipe["name"], recipe["text"])
    lines = [ln for ln in recipe["lines"] if not ln["sub_recipe_book_no"]]
    return prompt.book_prompt(recipe["name"], lines) if lines else None


def _bool(v) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in ("true", "yes", "1")
    return bool(v)


def to_record(recipe: dict, answer: dict | None) -> dict:
    """The arab_extracted record of a recipe from the parsed LLM answer (None = no answer)."""
    items = [i for i in (answer or {}).get("ingredients", []) if isinstance(i, dict)]
    ingredients = []
    if recipe["recipe_source"] == "lu_table1":
        for i in items:
            ingredients.append({
                "mention": str(i.get("mention", "")).strip(), "line_no": 1, "grams": None,
                "optional": _bool(i.get("optional", False)), "sub_recipe_book_no": None,
                "evidence": str(i.get("evidence", "")).strip(),
            })
    else:
        by_line: dict[int, list[dict]] = {}
        for i in items:
            try:
                by_line.setdefault(int(float(i.get("line_no"))), []).append(i)
            except (TypeError, ValueError):
                by_line.setdefault(-1, []).append(i)
        sheet = {ln["line_no"] for ln in recipe["lines"]}
        for ln in recipe["lines"]:
            if ln["sub_recipe_book_no"]:
                ingredients.append({
                    "mention": ln["ingredient_text"], "line_no": ln["line_no"],
                    "grams": ln["grams"], "optional": False,
                    "sub_recipe_book_no": int(ln["sub_recipe_book_no"]),
                    "evidence": ln["ingredient_text"],
                })
                continue
            for i in by_line.get(ln["line_no"], []):
                ingredients.append({
                    "mention": str(i.get("mention", "")).strip(), "line_no": ln["line_no"],
                    "grams": ln["grams"], "optional": _bool(i.get("optional", False)),
                    "sub_recipe_book_no": None, "evidence": str(i.get("evidence", "")).strip(),
                })
        # lines the LLM invented (not on the sheet) are kept, so problems() can report them
        for no, extra in sorted(by_line.items()):
            if no not in sheet:
                for i in extra:
                    ingredients.append({
                        "mention": str(i.get("mention", "")).strip(), "line_no": no,
                        "grams": None, "optional": _bool(i.get("optional", False)),
                        "sub_recipe_book_no": None,
                        "evidence": str(i.get("evidence", "")).strip(),
                    })
    return {
        "recipe_id": recipe["recipe_id"], "recipe_source": recipe["recipe_source"],
        "dish_slug": recipe["dish_slug"], "recipe_ref": recipe["recipe_ref"],
        "prompt_version": prompt.PROMPT_VERSION, "ingredients": ingredients,
    }


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip().casefold()


def problems(record: dict, recipe: dict) -> list[str]:
    """What is wrong with a record: evidence not found in the recipe text (case- and
    space-insensitive), an empty mention, a book line missing or extra, no ingredient at all."""
    out = []
    ings = record["ingredients"]
    if not ings:
        return ["no ingredient was returned"]
    lines = {ln["line_no"]: ln for ln in recipe["lines"]}
    for i in ings:
        where = f"line {i['line_no']}" if recipe["recipe_source"] == "aub_book" else "the list"
        if not i["mention"]:
            out.append(f"{where}: empty mention")
        if recipe["recipe_source"] == "lu_table1":
            source = recipe["text"]
        else:
            source = lines[i["line_no"]]["ingredient_text"] if i["line_no"] in lines else ""
        if not i["evidence"] or _norm(i["evidence"]) not in _norm(source):
            out.append(f"{where}: evidence {i['evidence']!r} is not in the text")
    if recipe["recipe_source"] == "aub_book":
        given = {i["line_no"] for i in ings}
        for no in sorted(set(lines) - given):
            out.append(f"line {no} is missing")
        for no in sorted(given - set(lines)):
            out.append(f"line {no} does not exist in this recipe")
    return out


def _ask(prompts: list[str]) -> list[dict | None]:
    texts = llm.generate(prompts, system=prompt.SYSTEM, max_new_tokens=MAX_NEW_TOKENS)
    return [llm.parse_json(t, ("ingredients",)) for t in texts]


def run(recipes: list[dict], limit: int | None = None, log: Log = print) -> list[dict]:
    """Extract every recipe (the first ``limit`` if given), batched; one retry with the
    problems listed; records that are still wrong are kept and logged."""
    todo = recipes[:limit] if limit else list(recipes)
    prompts = [prompt_for(r) for r in todo]
    asked = [i for i, p in enumerate(prompts) if p is not None]
    answers: list[dict | None] = [None] * len(todo)
    for i, a in zip(asked, _ask([prompts[i] for i in asked]), strict=True):
        answers[i] = a
    records = [to_record(r, a) for r, a in zip(todo, answers, strict=True)]

    retry = [i for i in asked if problems(records[i], todo[i])]
    if retry:
        log(f"retrying {len(retry)} recipe(s) with their problems listed; the first ones:")
        for i in retry[:5]:
            log(f"  {todo[i]['recipe_id']}: " + "; ".join(problems(records[i], todo[i])[:3]))
        again = _ask([prompts[i] + prompt.retry_suffix(problems(records[i], todo[i]))
                      for i in retry])
        for i, a in zip(retry, again, strict=True):
            if a is not None:
                records[i] = to_record(todo[i], a)
    for i, rec in enumerate(records):
        left = problems(rec, todo[i]) if prompts[i] is not None else []
        if left:
            log(f"KEPT WITH PROBLEMS {rec['recipe_id']}: " + "; ".join(left[:5])
                + (f" (+{len(left) - 5} more)" if len(left) > 5 else ""))
    return records


def extract(recipe: dict) -> dict:
    """One arab_extracted record (adds recipe_id, recipe_source, prompt_version)."""
    return run([recipe])[0]
