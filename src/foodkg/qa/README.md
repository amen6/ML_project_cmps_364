# foodkg.qa: from a question to a cited answer (Member 3)

The answer step (`prompt.py`, `answer.py`) is tuned only on questions about training dishes;
Member 3 never sees the test questions before Sun Dec 6, so nobody can fit the prompt to them.

The bottom row of the system diagram: question → linked entities → candidate paths → top 5
(any ranker) → prompt → LLM → JSON verdict with citations.

| Module | Does |
|---|---|
| `normalize.py` (done) | `normalize(text)`: drop Arabic diacritics and tatweel; أ إ آ ٱ → ا, ى → ي, ة → ه, ؤ → و, ئ → ي; lowercase Latin; punctuation → space. Tests: `tests/test_link.py` |
| `link.py` (done) | `link(question, aliases, fuzzy_threshold=90)` → `{"dish", "condition", "allergen", "nutrient", "matches"}`: exact alias match on whole tokens (longest per node type; the first word may carry an attached Arabic و ف ب ل ك or لل; words of the matched dish name are not reused), rapidfuzz `partial_ratio` ≥ 90 only if no dish matched; nutrients by keyword (`NUTRIENT_WORDS`). Tests: `tests/test_link.py` (20 tricky names) |
| `retrieve.py` (done) | `retrieve(question, graph, ranker, k=5, aliases=None)` → `{"entities", "n_candidates", "paths"}`: `link` → `graph.paths.candidate_paths` (hops, cap and fuzzy threshold from `configs/m2.yaml`) → `ranker.rank` → top k, each path + `"score"`. No dish linked → `paths = []`. `link_and_candidates(question, graph)` gives the first two steps alone (S16 miss analysis). The ranker is a parameter (BM25, untrained, M2 stage 1 or 2), so every graph system runs the same code; the oracle passes `gold_paths` instead. Tests: `tests/test_retrieve.py` |
| `prompt.py` (done) | `build(question, qtype, facts, lang)`: the one prompt every system uses: numbered facts, then the question. Rules: answer only from the facts; cite fact numbers; say "may contain" for facts marked predicted; answer "I don't know" when no fact supports a verdict. `facts=None` (LLM only): "Answer from what you know." instead of the facts. `PROMPT_VERSION = "v1"` (bump on every change; frozen at gate 2). Tests: `tests/test_answer.py` |
| `answer.py` (done) | `answer_many(items)` / `answer(question, qtype, facts=None, lang="en")` → `{"verdict", "reason", "cited", "raw_output", "parse_ok"}`: `foodkg.llm.generate_json` (one retry built in); still unparseable → `parse_ok False`, `verdict ""`; verdict through `verdict.normalize` (two-constraint kept as `a \| b`); citations outside 1..k dropped. Tests: `tests/test_answer.py` (fake-LLM tests skip until `foodkg.llm` is merged) |

The not-medical-advice notice is added by code (demo), never by the LLM.

## Walking skeleton (Sun Nov 29, with Member 4)

On the toy graph (`tests/fixtures/toy_graph/`), then on the 20 dev questions about training
dishes (`data/dev/`; never test questions, LEAKAGE rule 20): `link` → `paths` →
BM25 top 5 → `prompt` → `llm` → `answer` → Member 4's scorer. Stand-ins: most-frequent
levels instead of M1, BM25 instead of M2. Everything later replaces a stand-in.

Tests to add: Arabic normalisation cases; linking of `tabouli` / `تبوله` / `tabbouleh`;
`answer.py` on 5 hand-made fact sets with a fake LLM (no GPU in CI).
