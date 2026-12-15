# demo/: the question-answering demo (Member 1, phase 3)

A Gradio app that shows, for a question in English or Arabic, the verdict **and the facts
behind it**. It is slide 12 of the presentation, with a 2-minute backup video in case the
live demo fails.

## What the screen shows

One screen, made for a phone (scan the QR code) and a laptop or projector alike: green,
playful, few words, with motion (floating food, stickers that stamp down, confetti for a good
verdict, a bubbling pot while the answer is made). Motion is switched off for visitors who ask
their system for reduced motion.

- **Inputs:** a question box (English or Arabic; Enter sends), **Ask ✨**, and **🎲 Surprise
  me**, which asks a random question of `demo/examples.json` (every one once before any repeats).
  The empty box cycles through the 4 written example questions as its placeholder.
- **The answer card:**
  - the dish (English and Arabic names);
  - the verdict as one sticker per part, **computed from the five graph facts by our rule table**
    (`foodkg.eval.traceability.derive`, the check behind "verdict follows from the cited facts"),
    saying what it is about (🧂 Salt, ❤️ Heart disease, 🥛 Milk ...): green for low / fine / does
    not contain, amber for medium / limit / may contain, red for high / avoid / contains, grey for
    "I don't know";
  - a line saying whether the language model's own verdict agrees (when it does not, it names both);
  - the model's sentence, its citations as numbered bubbles (not shown if it drifted into
    Chinese, which Qwen now and then does);
  - **Why?**: the five facts the answer was given, each a chain (dish → has → salt: high → limit
    for → high blood pressure), the cited ones lit, each with its source (book, LU lab, USDA,
    recipe, guideline, allergen map; the whole source on hover), M1's predictions dashed and
    tagged "🤖 M1 prediction";
  - **Graph view** (on demand): the same facts drawn as a graph (`graph_svg()`, plain SVG).
- Friendly cards for an empty box, a question that names no nutrient, condition or allergy, a dish
  the graph does not have, and any error (never a stack trace). A dish the graph does not have
  (or a question with no graph facts) gets the grey "I don't know" at once: with no facts there is
  nothing to answer from, so the LLM is not asked (it would answer from its own knowledge).
- While an answer is made: a bubbling pot, the pipeline steps lighting up, and a seconds counter.
- On a wide screen, a **QR code of the page's own link** (the gradio.live link when shared). The
  link changes at every launch, so the code is drawn by the page (`qr_svg()`, no extra library)
  rather than printed on a slide.
- Always visible: the not-medical-advice notice, and which graph, retriever and LLM are running.

## The tested questions (`demo/examples.json`)

Questions about **training dishes only**, from M2's generated questions (`m2_val`, `m2_train`),
spread over the 4 types and both languages, each kept only if the demo answered it right in a
check run: the verdict equals the reference and follows from the facts it cites
(`foodkg.eval.traceability.check`). Make it once in Colab (T4), then commit it:

```bash
python demo/app.py --make-examples 50
```

At every start-up the demo answers each of them again (quick: the LLM disk cache) and puts on the
dice only those answered right **in this session**, with the same check; the console says how
many. `tests/test_demo.py` checks that every one is about a training dish.

## How it works

It calls the same pipeline as the `ours` system (`foodkg.qa.retrieve` with the M2 ranker on
`edges_repaired`, then `foodkg.qa.answer`), so the demo shows exactly what we evaluate.
Models load once at start-up, not per question.

```bash
pip install -e ".[llm,demo]"
python demo/app.py --share                           # Colab: prints a public link
python demo/app.py --share --graph v0 --ranker bm25  # the J24 skeleton
```

- Start-up, in order: load the graph and the ranker; answer the tested questions (above); load
  the LLM and run it once (cache hits never load it, and the first typed question would wait
  minutes); then print the link. Start it about 10 minutes before the demo.
- An answer is remembered for the session (the pipeline is deterministic, greedy LLM), so a
  question asked again, and every dice question, shows at once. The pipeline runs one question at
  a time (one T4, `Demo._lock`); a remembered answer never waits for it, so a phone rolling the dice
  is not held up by a new question being written on the laptop.
- The retriever is M2 once `configs/m2.yaml` has the final checkpoints, BM25 until then.
- The 4 example questions (2 English, 2 Arabic) are about training dishes and were written for
  the demo: never put a test question here (LEAKAGE rule 20).
- `Demo.ask_full(question, condition, allergen)` still adds a condition or allergy to a question
  that does not name one (what the question says wins); the page has no dropdowns for it.

Tests: `tests/test_demo.py` (toy graph, fake LLM). Colab cells: `notebooks/jad_data.ipynb`, part 10.

## v1 beside v2 (D68)

Every answer card shows **v1** (the language model reads M2's five facts) beside **v2** (the rule
table reads the graph facts with the settings of `results/v2/choice.json`, D65), with one line when
they differ and a list of the facts v2 read. The **⚖️ v1 vs v2** button picks a question about a
*training* dish (from `data/val/questions.jsonl`, never a test set) that v1 answered wrong and v2
right when the demo started.

## Without a GPU (`--no-llm`, also automatic when Colab gives no GPU)

v2 needs no language model, so it answers every question on a CPU. v1 shows the answers already in
the LLM's disk cache on Drive (every tested question of the dice); a new typed question shows "v1
offline" beside v2's answer. The ⚖️ v1 vs v2 button needs fresh v1 answers, so it is hidden then.
