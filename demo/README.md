# demo/: the question-answering demo (Member 1, phase 3)

A Gradio app that shows, for a question in English or Arabic, the verdict **and the facts
behind it**. It is slide 12 of the presentation, with a 2-minute backup video in case the
live demo fails.

## What the screen shows

Two tabs.

- **Ask.** Inputs: a question box (English or Arabic), a condition dropdown
  (`schema.CONDITIONS` + none), an allergy dropdown (`schema.ALLERGENS` + none), **Ask**, and
  **Random tested question**, which picks one of the questions of `demo/examples.json` and asks
  it. Outputs: the verdict **computed from the five graph facts by our rule table**
  (`foodkg.eval.traceability.derive`, the check behind "verdict follows from the cited facts"),
  with a line saying whether the language model's own verdict agrees (when it does not, the
  warning names both), as a coloured badge (green: low / fine / does not contain; orange:
  medium / limit / may contain; red: high / avoid / contains), the answer sentence, **the five facts
  the answer was given, drawn as a graph** (dish → ingredient → allergen group, dish → level →
  condition; cited facts orange, M1's predictions dashed), and the cited facts with their source
  and a **"predicted"** badge for M1 facts.
- **Explore a dish.** Pick one of the Arab dishes: its neighbourhood in the graph (ingredients,
  M1's may-contain guesses, nutrient levels, the allergen groups of its ingredients, the guideline
  rules its levels trigger), as a graph and as a table with sources.
- Always visible: the not-medical-advice notice, and which graph and retriever are running.

The graph is plain SVG made by `graph_svg()`: no extra library.

## The tested questions (`demo/examples.json`)

Questions about **training dishes only**, from M2's generated questions (`m2_val`, `m2_train`),
spread over the 4 types and both languages, each kept only if the demo answered it right in a
check run: the verdict equals the reference and follows from the facts it cites
(`foodkg.eval.traceability.check`). Make it once in Colab (T4), then commit it:

```bash
python demo/app.py --make-examples 50
```

The page says how the questions were chosen. `tests/test_demo.py` checks that every one is
about a training dish.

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
