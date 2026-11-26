# data/test/: the two hand-made test sets

**Frozen at the tag `gate1-data` (Sun Nov 29), before any model is trained.** After that,
a change needs the whole team's agreement and a note in the report. Never use these files
for training, tuning, prompts or templates ([docs/LEAKAGE.md](../../docs/LEAKAGE.md)).

| File | What | Owner | When |
|---|---|---|---|
| `questions.jsonl` | **test set 1**: ~200 questions with reference verdicts (q001–q100 Amen, q101–q200 Jouni) | 4 (and 2) | gate 1 (gold edge ids: phase 2, with 1) |
| `allergen_table.csv` | the hand reading of the 30 LU lists: 30 dishes × 12 allergen groups | 2 (committed by 4) | gate 1 |
| `consistency.jsonl` | 30 questions × 3 rewordings | 4 | gate 1 |
| `unanswerable.jsonl` | 20 questions the graph cannot answer | 4 | gate 1 |
| `triples_labeled.csv` | **test set 2**: 200 extracted triples marked correct / wrong | 1 | phase 2 |
| `blind_answers_member1.csv` | Member 1's independent answers to 40 questions | 1 | phase 2 |

Formats with examples: [docs/DATA_CONTRACTS.md §2](../../docs/DATA_CONTRACTS.md#2-test-sets-repodatatest-frozen-at-gate1-data).

## How the questions are written (Members 4 and 2)

Member 4 writes the level and suitability questions, the consistency rewordings and the
unanswerable questions; Member 2 writes the allergen and two-constraint questions and the
hand-read allergen table of the 30 test dishes. **Member 3 (M2) reads none of them before the final M2
checkpoints are frozen (Sun Dec 6)**, and Member 1 (extraction) sees them only after the
extraction is frozen (LEAKAGE rule 20).


- Only about the **30 test dishes** in `data/manual/split.json` (the LU-measured dishes).
- ~50 each of `level`, `allergen`, `suitability`, `two_constraint`; ~50 of the 200 in Arabic.
- References come from the **sources**, not from our graph:
  - level: the LU value through `foodkg.levels` (salt from the **sodium** column:
    `levels.sodium_mg_to_salt_g`, D5);
  - suitability: the dish's LU levels through `rules.csv` and
    `foodkg.verdict.condition_verdict` (worst rule wins; "I don't know" if a needed level is
    missing);
  - allergen: the **LU ingredient list read by hand** (F1000 Table 1) against the 14 EU
    groups; only `contains`, `does not contain` or `I don't know` (never "may contain");
  - two-constraint: `"<suitability> | <allergen>"`, both parts must be right.
- Each reference has a one-line reason and its source (table, row).
- The one-page **verdict guide** (Member 4) explains these rules for the writers.
- Written in the Google Sheet "P12 test questions" (Amen's Drive, shared with Jouni only),
  converted to JSONL by `src/foodkg/eval/sheet_to_jsonl.py`, which **computes** the level and
  suitability references from the sources and the allergen parts from `allergen_table.csv`.
- Any test that reads these files skips when they are absent (Jad's and Moussa's clones hide
  them, `tools/hide_test_set.sh`).

### Balance (D14): the 30 dishes are mostly one level per nutrient

| Nutrient | low | medium | high |
|---|---|---|---|
| fat | 4 | 26 | 0 |
| saturated fat | 6 | 24 | 0 |
| sugars | 30 | 0 | 0 |
| salt | 0 | 27 | 3 |

So: put **all 13 minority pairs** in the level questions (fat low: batata mihshi, fattoush,
kousa mihshi, malfouf mihshi; saturated fat low: batata mihshi, foul mudammas, kousa mihshi,
loubieh bi zeit, malfouf mihshi, mujaddara; salt high: falafel, fatayer sabanekh, malfouf
mihshi), keep sugars questions few, and aim for **no verdict above 60% within a type**
(`configs/eval.yaml`). Recheck these counts after the numbers are checked.

### Allergen references: read the lists the same way (D11, D12)

- Annex II wording: **pine nuts are not "nuts"** (only almond, hazelnut, walnut, cashew,
  pecan, Brazil, pistachio, macadamia); butter and yoghurt are milk; bulgur, flour, bread,
  semolina are gluten; tahini is sesame.
- Everything the LU list names counts, including "served with" sauces; "A and/or B" counts
  both. If the group comes **only** from an "optional" item or from an unspecified part
  ("basic vegetable stuffing"), the reference is `I don't know`.
- `does not contain` only when the whole list is known and no item is in the group.
- No questions about sulphites or lupin (ingredient lists cannot show them).

## Reference fixes after gate 1

The set is frozen; a reference that turns out wrong (e.g. found through Jad's blind answers)
is fixed only with the team's agreement, and listed here (the report mentions every fix):

| qid | old reference | new reference | why | agreed (date) |
|---|---|---|---|---|

## Quality checks

- Member 1 answers 40 questions blind (phase 2); Member 4 reports the agreement and logs
  every reference fixed before scoring.
- Optional: an AUB nutrition faculty member reviews 20 references.
