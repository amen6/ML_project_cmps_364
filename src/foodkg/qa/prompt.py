"""The one answer prompt every system uses (LEAKAGE rule 14: same LLM, prompt, k = 5).

    from foodkg.qa.prompt import build
    build("Is falafel OK for high blood pressure?", "suitability", facts, "en")

``facts`` is a list of path dicts (graph systems) or passage dicts (text RAG), each with at
least ``text`` and ``predicted``; ``None`` is the LLM-only system, whose prompt says "Answer
from what you know." instead of the two "Use ONLY the numbered facts" lines and the facts.

The wording is tuned only on questions about training dishes (dev questions and generated
ones), never on test questions (LEAKAGE rule 20). Bump PROMPT_VERSION on every change;
frozen at gate 2 (Thu Dec 3).

Owner: Member 3. See README.md.
"""

from __future__ import annotations

from foodkg import verdict

PROMPT_VERSION = "v1"

_INTRO = (
    "You answer questions about Arab dishes for people with a health condition or a food "
    "allergy."
)
_WITH_FACTS = "Use ONLY the numbered facts below. Do not use outside knowledge."
_WITHOUT_FACTS = "Answer from what you know."
_PREDICTED = " (predicted)"


def _quote(values) -> str:
    return ", ".join(f'"{v}"' for v in values)


def allowed_verdicts(qtype: str) -> str:
    """The verdict line's list for a question type, from foodkg.verdict."""
    unknown = f'"{verdict.UNKNOWN}"'
    if qtype == "level":
        return f"{_quote(verdict.LEVEL_VERDICTS)}, {unknown}"
    if qtype == "allergen":
        return f"{_quote(verdict.ALLERGEN_VERDICTS)}, {unknown}"
    if qtype == "suitability":
        return f"{_quote(verdict.CONDITION_VERDICTS)}, {unknown}"
    if qtype == "two_constraint":
        cond = " or ".join(verdict.CONDITION_VERDICTS)
        alg = " or ".join(verdict.ALLERGEN_VERDICTS)
        example = verdict.two_constraint_verdict("limit", "contains")
        return f'"<{cond}>{verdict.TWO_SEP}<{alg}>" (for example "{example}"), {unknown}'
    raise ValueError(f"unknown question type {qtype!r}")


def fact_lines(facts: list[dict]) -> list[str]:
    """``[1] <text>`` lines; a predicted fact always carries "(predicted)"."""
    lines = []
    for i, f in enumerate(facts, start=1):
        text = str(f["text"]).strip()
        if f.get("predicted") and _PREDICTED.strip() not in text:
            text = text.rstrip(".") + _PREDICTED + "."
        lines.append(f"[{i}] {text}")
    return lines


def build(question: str, qtype: str, facts: list[dict] | None, lang: str) -> str:
    """The full prompt. ``lang`` is the question's language (``en`` / ``ar``); the reason is
    asked "in the language of the question", so the wording is the same for both."""
    if lang not in ("en", "ar"):
        raise ValueError(f"unknown language {lang!r}")
    lines = [_INTRO]
    if facts is None:
        lines.append(_WITHOUT_FACTS)
    else:
        lines += [_WITH_FACTS, "Facts:"]
        lines += fact_lines(facts) or ["(no facts)"]
    lines += [
        f"Question: {question.strip()}",
        'Answer with JSON only: {"verdict": ..., "reason": ..., "cited": [...]}',
        f'- "verdict" is one of: {allowed_verdicts(qtype)}',
        '- "reason" is one sentence in the language of the question',
        '- "cited" lists the numbers of the facts you used',
        "- a fact marked (predicted) is a model guess: if an allergen answer rests only on "
        'predicted facts, the verdict is "may contain"',
        f'- if the facts do not decide the question, the verdict is "{verdict.UNKNOWN}" and '
        "cited is []",
    ]
    return "\n".join(lines)
