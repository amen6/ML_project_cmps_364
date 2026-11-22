# data/test/: the two hand-made test sets

**Frozen at the tag `gate1-data` (Tue Nov 24), before any model is trained.** After that,
a change needs the whole team's agreement and a note in the report. Never use these files
for training, tuning, prompts or templates ([docs/LEAKAGE.md](../../docs/LEAKAGE.md)).

| File | What | Owner | When |
|---|---|---|---|
| `questions.jsonl` | **test set 1**: ~200 questions with reference verdicts | 4 | week 1 (gold edge ids: week 2, with 1) |
| `consistency.jsonl` | 30 questions × 3 rewordings | 4 | week 1 |
| `unanswerable.jsonl` | 20 questions the graph cannot answer | 4 | week 1 |
| `triples_labeled.csv` | **test set 2**: 200 extracted triples marked correct / wrong | 1 | week 2 |
| `blind_answers_member1.csv` | Member 1's independent answers to 40 questions | 1 | week 2 |

Formats with examples: [docs/DATA_CONTRACTS.md §2](../../docs/DATA_CONTRACTS.md#2-test-sets-repodatatest-frozen-at-gate1-data).

## How the questions are written (Member 4)

- Only about the **30% test dishes** in `data/manual/split.json`.
- ~50 each of `level`, `allergen`, `suitability`, `two_constraint`; ~50 of the 200 in Arabic.
- Only nutrients the tables report for that dish.
- References come from the **sources**, not from our graph:
  - level: the AUB/FAO value through `foodkg.levels`;
  - suitability: the dish's levels through `rules.csv` and `foodkg.verdict.condition_verdict`
    (worst rule wins; "I don't know" if a needed level is missing);
  - allergen: the **recipe text read by hand** against the 14 EU groups; only `contains`,
    `does not contain` or `I don't know` (never "may contain");
  - two-constraint: `"<suitability> | <allergen>"`, both parts must be right.
- Each reference has a one-line reason and its source (page).
- The one-page **verdict guide** (Member 4) explains these rules for the writers.
- Written in a Google Sheet, converted to JSONL by `src/foodkg/eval/sheet_to_jsonl.py`
  (with a pytest check).

## Quality checks

- Member 1 answers 40 questions blind (week 2); Member 4 reports the agreement and logs
  every reference fixed before scoring.
- Optional: an AUB nutrition faculty member reviews 20 references.
