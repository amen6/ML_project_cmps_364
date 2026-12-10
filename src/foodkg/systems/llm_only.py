"""LLM-only system: the question alone, no facts (the prompt says "Answer from what you know").

Owner: Member 4.
"""

from __future__ import annotations

from collections.abc import Sequence

from foodkg.systems.runs import answer_lines


def run(questions: Sequence[dict], *, system: str = "llm_only", seed: int = 0) -> list[dict]:
    return answer_lines(questions, [None] * len(questions), system, seed)
