# demo/: the question-answering demo (Member 1, phase 3)

A Gradio app that shows, for a question in English or Arabic, the verdict **and the facts
behind it**. It is slide 12 of the presentation, with a 2-minute backup video in case the
live demo fails.

## What the screen shows

- **Inputs:** a question box (English or Arabic); a condition dropdown (`schema.CONDITIONS`
  + none); an allergy dropdown (`schema.ALLERGENS` + none).
- **Outputs:** the verdict; the answer sentence; a table of the cited facts with their source
  (page, recipe, USDA id, guideline) and a **"predicted"** badge for M1 facts; the
  not-medical-advice notice (added by code, always visible).

## How it works

It calls the same pipeline as the `ours` system (`foodkg.qa.retrieve` with the M2 ranker on
`edges_repaired`, then `foodkg.qa.answer`), so the demo shows exactly what we evaluate.
Load models once at start-up, not per question.

```bash
pip install -e ".[llm,demo]"
python demo/app.py --share                           # Colab: prints a public link
python demo/app.py --share --graph v0 --ranker bm25  # the J24 skeleton
```

- A choice in a dropdown is added to the question, in its language, unless the question already
  names a condition (or an allergen) itself: what the question says wins.
- The retriever is M2 once `configs/m2.yaml` has the final checkpoints, BM25 until then; the
  bottom line of the page says which graph and retriever are running.
- The 4 example questions (2 English, 2 Arabic) are about training dishes and were written for
  the demo: never put a test question here (LEAKAGE rule 20). `app.py` answers them once at
  start-up, which loads the LLM.

Tests: `tests/test_demo.py` (toy graph, fake LLM). Colab cells: `notebooks/jad_data.ipynb`, part 10.
