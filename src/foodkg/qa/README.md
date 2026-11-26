# foodkg.qa: from a question to a cited answer (Member 3)

The answer step (`prompt.py`, `answer.py`) is tuned only on questions about training dishes;
Member 3 never sees the test questions before Sun Dec 6, so nobody can fit the prompt to them.

The bottom row of the system diagram: question → linked entities → candidate paths → top 5
(any ranker) → prompt → LLM → JSON verdict with citations.

| Module | Does |
|---|---|
| `normalize.py` (done) | `normalize(text)`: drop Arabic diacritics and tatweel; أ إ آ ٱ → ا, ى → ي, ة → ه, ؤ → و, ئ → ي; lowercase Latin; punctuation → space. Tests: `tests/test_link.py` |
| `link.py` (done) | `link(question, aliases, fuzzy_threshold=90)` → `{"dish", "condition", "allergen", "nutrient", "matches"}`: exact alias match on whole tokens (longest per node type; the first word may carry an attached Arabic و ف ب ل ك or لل; words of the matched dish name are not reused), rapidfuzz `partial_ratio` ≥ 90 only if no dish matched; nutrients by keyword (`NUTRIENT_WORDS`). Tests: `tests/test_link.py` (20 tricky names) |
| `retrieve.py` | `retrieve(question, graph, ranker, k=5)`: link → `graph.paths` candidates → rank → top k. The ranker is a parameter, so BM25, untrained, M2 and gold paths (oracle) all go through the same code |
| `prompt.py` | the one prompt every system uses: numbered facts, then the question. Rules: answer only from the facts; cite fact numbers; say "may contain" for facts marked predicted; answer "I don't know" when no fact supports a verdict |
| `answer.py` | call `foodkg.llm`, parse `{"verdict", "reason", "cited"}`, retry once if it does not parse (a second failure counts as wrong), check the verdict is in `foodkg.verdict`'s vocabulary |

The not-medical-advice notice is added by code (demo), never by the LLM.

## Walking skeleton (Sun Nov 29, with Member 4)

On the toy graph (`tests/fixtures/toy_graph/`), then on the 20 dev questions about training
dishes (`data/dev/`; never test questions, LEAKAGE rule 20): `link` → `paths` →
BM25 top 5 → `prompt` → `llm` → `answer` → Member 4's scorer. Stand-ins: most-frequent
levels instead of M1, BM25 instead of M2. Everything later replaces a stand-in.

Tests to add: Arabic normalisation cases; linking of `tabouli` / `تبوله` / `tabbouleh`;
`answer.py` on 5 hand-made fact sets with a fake LLM (no GPU in CI).
