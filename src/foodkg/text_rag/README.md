# foodkg.text_rag: passage index for the text RAG system (Member 4)

Text RAG is the "standard retrieval" baseline: the LLM answers from the 5 most similar
**text passages** instead of graph paths.

| Module | Does |
|---|---|
| [`index.py`](index.py) | `python -m foodkg.text_rag.index`: embed every passage in `passages` (from Member 1) with the **untrained** `multilingual-e5-small` ("passage: " prefix); save `text_rag_index`; `load().search(question, k=5)` with the "query: " prefix |

Passages: one per recipe, per table row (as a sentence), per rule (its guideline sentence),
plus the 4 level-cutoff sentences from `foodkg.levels.cutoff_sentences()`, so text RAG gets
the same information as the graph. Member 4's `systems/text_rag.py` calls `search` and passes
the 5 passages to the shared prompt.
