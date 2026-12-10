"""Text RAG system: the 5 passages most similar to the question, as numbered facts.

Owner: Member 4. Index: ``foodkg.text_rag.index``.
"""

from __future__ import annotations

from collections.abc import Sequence

from foodkg.systems.runs import answer_lines


def facts(index, question: str, k: int = 5) -> list[dict]:
    """The passages in the shape the prompt expects; a passage is never M1-predicted."""
    return [{"text": p["text"], "predicted": False, "edge_ids": [],
             "passage_id": p["passage_id"]} for p in index.search(question, k)]


def run(questions: Sequence[dict], index, *, k: int = 5, system: str = "text_rag",
        seed: int = 0) -> list[dict]:
    return answer_lines(questions, [facts(index, q["question"], k) for q in questions],
                        system, seed)
