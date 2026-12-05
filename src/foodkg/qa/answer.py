"""The answer step: numbered facts in, JSON verdict out. Every system calls it.

    from foodkg.qa.answer import answer, answer_many
    answer("Is falafel OK for high blood pressure?", "suitability", facts, "en")
    # {"verdict": "limit", "reason": "...", "cited": [1, 2], "raw_output": "...", "parse_ok": True}

1. ``qa.prompt.build`` writes the prompt (``facts=None``: the LLM-only system).
2. ``foodkg.llm.generate_json`` calls the LLM, parses the first JSON object and retries once
   if it does not parse or lacks a key (the retry is built into foodkg.llm).
3. Still unparseable -> ``parse_ok = False``, ``verdict = ""`` (scored as wrong).
4. The verdict goes through ``verdict.normalize`` (both parts for a two-constraint answer,
   kept as ``"a | b"``); ``cited`` keeps only whole numbers between 1 and k (k = the number
   of facts given), without repeats.

``raw_output`` is the JSON object foodkg.llm parsed (as text), or ``None`` when nothing
parsed: generate_json returns the parsed object, not the model's text.

Owner: Member 3. See README.md.
"""

from __future__ import annotations

import json

from foodkg import verdict
from foodkg.qa.prompt import build

REQUIRED_KEYS = ("verdict", "reason", "cited")


def _verdict(raw, qtype: str) -> str:
    v = verdict.normalize(str(raw))
    if qtype == "two_constraint" and verdict.TWO_SEP.strip() in v:
        try:
            return verdict.two_constraint_verdict(*verdict.split_two_constraint(v))
        except ValueError:
            return v
    return v


def _cited(raw, k: int) -> list[int]:
    if not isinstance(raw, list):
        raw = [raw]
    out: list[int] = []
    for c in raw:
        if isinstance(c, bool):
            continue
        if isinstance(c, str) and c.strip().lstrip("[").rstrip("]").isdigit():
            c = int(c.strip().lstrip("[").rstrip("]"))
        if isinstance(c, float) and c.is_integer():
            c = int(c)
        if isinstance(c, int) and 1 <= c <= k and c not in out:
            out.append(c)
    return out


def result(parsed: dict | None, qtype: str, k: int) -> dict:
    """Turn what generate_json returned into the answer dict (no LLM call)."""
    if not isinstance(parsed, dict) or not all(key in parsed for key in REQUIRED_KEYS):
        return {
            "verdict": "",
            "reason": "",
            "cited": [],
            "raw_output": None if parsed is None else json.dumps(parsed, ensure_ascii=False),
            "parse_ok": False,
        }
    return {
        "verdict": _verdict(parsed["verdict"], qtype),
        "reason": str(parsed["reason"]).strip(),
        "cited": _cited(parsed["cited"], k),
        "raw_output": json.dumps(parsed, ensure_ascii=False),
        "parse_ok": True,
    }


def answer_many(items: list[dict]) -> list[dict]:
    """items: {"question", "type", "facts" (list of path dicts or None), "lang"}.
    Returns per item {"verdict", "reason", "cited", "raw_output", "parse_ok"}, in order."""
    from foodkg import llm  # imported here: torch and the model load only when needed

    prompts = [build(it["question"], it["type"], it.get("facts"), it["lang"]) for it in items]
    parsed = llm.generate_json(prompts, required_keys=REQUIRED_KEYS) if prompts else []
    return [
        result(p, it["type"], len(it.get("facts") or []))
        for p, it in zip(parsed, items, strict=True)
    ]


def answer(question: str, qtype: str, facts: list[dict] | None = None, lang: str = "en") -> dict:
    """One item: see answer_many."""
    item = {"question": question, "type": qtype, "facts": facts, "lang": lang}
    return answer_many([item])[0]
