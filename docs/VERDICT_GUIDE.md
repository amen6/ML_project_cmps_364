# Verdict guide: how every reference answer is decided

**Owner: Amen (Member 4).** Written on Nov 25 from the decisions already taken
(D5, D8, D11, D12, D14); checked against `rules.csv` (r01–r13) and final on **Dec 5**.
Who uses it: the test writers (Amen, Jouni), Jad for his 40 blind answers, Moussa for the
gold paths of his training questions, and the scorer. The code that implements these rules
is `foodkg.levels` and `foodkg.verdict`: when this page and the code disagree, the code is
fixed (by a `shared/` PR) and this page with it.

This page contains **no test question**, so everyone may read it.

---

## 1. The four question types and their verdicts

| Type | Asks | Reference verdicts | Computed by |
|---|---|---|---|
| `level` | a dish's level of one nutrient | `low`, `medium`, `high`, `I don't know` | `levels.level_of` → `verdict.level_verdict` |
| `suitability` | is a dish fine for a condition | `fine`, `limit`, `avoid`, `I don't know` | `verdict.condition_verdict` with `rules.csv` |
| `allergen` | does a dish contain an allergen group | `contains`, `does not contain`, `I don't know` | the hand-read allergen table |
| `two_constraint` | condition **and** allergen at once | `"<suitability> \| <allergen>"`, e.g. `limit \| contains` | both of the above; both parts must be right |

`may contain` is never a **reference**; a system may answer it (for M1-predicted facts) and the
scorer counts it as *cautious* in the allergen split. `I don't know` is a correct answer when
it is the reference.

---

## 2. Level questions

1. Take the dish's value per 100 g from the **source**: for the 30 test dishes, the `lu` row
   of `data/manual/arab_dish_nutrients.csv` (fat and saturated fat from Nutrients 2021 Table 1,
   sugars and sodium from F1000Research 2020 Table 3).
2. **Salt = sodium (mg) × 2.5 / 1000** (`levels.sodium_mg_to_salt_g`). Never use the printed
   salt column: it is rounded down (D5), which makes some high-salt dishes look medium.
3. Apply the UK front-of-pack cutoffs for food, per 100 g (`levels.CUTOFFS`):

| Nutrient | low (≤) | medium | high (>) |
|---|---|---|---|
| fat | 3.0 g | 3.0–17.5 g | 17.5 g |
| saturated fat | 1.5 g | 1.5–5.0 g | 5.0 g |
| sugars | 5.0 g | 5.0–22.5 g | 22.5 g |
| salt | 0.3 g | 0.3–1.5 g | 1.5 g |

   A value exactly on a cutoff goes to the lower level (3.0 g fat is `low`, 17.5 g is `medium`).
4. No value → `I don't know` (and better: don't write that question).
5. **Reason** (one line, with numbers): `620 mg sodium = 1.55 g salt per 100 g; high is above 1.5 g`.
   **Source**: `F1000Res 2020;9:1254 Table 3`.

Example (a training dish, from the book): kafta has 22.1 g fat per 100 g → `high`.

---

## 3. Suitability questions

1. The dish's four levels come from step 2 above.
2. The condition is one of `diabetes`, `high_blood_pressure`, `heart_disease`, `overweight`,
   `kidney_disease`.
3. Apply **`rules.csv`** (fixed at gate 1) with `verdict.condition_verdict`: every rule is
   "*nutrient level* → `limit_for` / `avoid_for` *condition*". **The worst rule that fires
   wins**: any `avoid_for` → `avoid`; otherwise any `limit_for` → `limit`; otherwise `fine`.
4. A rule on a nutrient the dish has no value for, which could make the answer worse than the
   known levels give → `I don't know` (a dish with unknown sugars is never `fine` for diabetes).
5. Never decide suitability by your own judgment or by another guideline: only the rule table.
6. **Reason**: `salt: high → avoid for high blood pressure (rule r04)`.
7. **Medium levels count** (D14): `rules.csv` has `medium → limit_for` rules where a guideline
   sets a tight daily cap: sugars for diabetes (r02), salt for high blood pressure (r05),
   saturated fat for heart disease (r07), salt for kidney disease (r13). Every other rule is
   about `high` levels.

Example (structure only): a dish with saturated fat `high`, and the rule
`saturated_fat high avoid_for heart_disease` → `avoid` for heart disease.

---

## 4. Allergen questions

Read the dish's **LU ingredient list by hand** (F1000Research 2020, Table 1) against the 14 EU
Annex II groups (`schema.ALLERGENS`). Never look at our graph or the LLM extraction (rule 3).

**Which ingredient is in which group** (D11, the Annex II wording):

| Group | Counts | Does **not** count |
|---|---|---|
| `gluten` | wheat and everything made from it: flour, bread, pita, bulgur (burghul), freekeh, semolina, couscous, moghrabieh, vermicelli (shaariyeh), pasta, kishk; barley, rye, oats | rice, corn, potato |
| `milk` | milk, laban (yoghurt), labneh, every cheese, butter, ghee (samneh), cream, kishk | coconut milk |
| `tree_nuts` | only almond, hazelnut, walnut, cashew, pecan, Brazil nut, pistachio, macadamia | **pine nuts**, coconut, nutmeg, chestnut |
| `sesame` | sesame seeds, tahini (tehineh), halawa | |
| `egg` | eggs in any form | |
| `fish` | any fish, fish sauce | |
| `crustaceans` | shrimp, prawns, crab, lobster | |
| `molluscs` | squid, octopus, mussels, clams | |
| `peanuts` | peanuts, peanut oil | |
| `soy` | soybeans, soy sauce, soy flour | fully refined soybean oil |
| `celery`, `mustard` | celery (stalk, leaf, seed, celeriac); mustard (seed, sauce) | |

**How to read a list** (the same conventions the extraction uses, DATA_CONTRACTS §3):
- Every item the list names counts, including what the dish is **served with**
  ("served with tahini sauce" → sesame).
- "A and/or B" → both count.
- If the group comes **only** from an *optional* item, or only from a part the list does not
  spell out ("basic stuffing", "dough") → `I don't know`.
- `does not contain` only when the whole list is known and no item is in the group.
- **No questions about sulphites or lupin** (D12): ingredient lists cannot show them.

**Reason**: `tahini is sesame (LU list: "chickpeas, tahini, lemon juice, garlic")`.

**The allergen table** (`data/test/allergen_table.csv`, Jouni, frozen at gate 1) records this
reading once for all 30 test dishes × 12 groups (360 rows: `dish_slug, allergen, verdict,
evidence, notes`), so every allergen and two-constraint reference comes from the same reading.

---

## 5. Two-constraint questions

A question that names a condition **and** an allergen, e.g. "Can someone with diabetes who is
allergic to sesame eat *dish*?". Reference = `"<suitability part> | <allergen part>"`
(`verdict.two_constraint_verdict`), e.g. `fine | contains`. It counts as correct only when
**both** parts are right. Write the reason for each part.

---

## 6. `I don't know`, unanswerable and consistency

- `I don't know` is the reference when the sources cannot decide (missing value, optional or
  unspecified part). Write few such questions in the main set; they are mostly in:
- **Unanswerable** (`unanswerable.jsonl`, 20): a dish that is not among our 101 (e.g. mansaf,
  kunafa, koshari) or a nutrient our graph has no level for (fibre, protein, iron, calories).
  Reference `I don't know`.
- **Consistency** (`consistency.jsonl`): 30 questions picked from the 200 (about 8 per type,
  English and Arabic), each reworded 3 times by the LLM. The meaning must not change (check
  each by eye); the reference is the original question's.

---

## 7. How to write a question

- Only about the **30 test dishes** (`split.json` → `test`). Use a name a person would type
  (common English spellings, or Arabic script), not the slug.
- One question per row; name the nutrient, condition or allergen explicitly.
- Plain, natural questions (no tricks, no double negatives). Arabic: everyday Lebanese
  Arabic or Modern Standard Arabic, dish names in Arabic script.
- **Balance** (D14): within each type, no verdict above 60% where the 30 dishes allow; put all
  13 minority level pairs in the level questions (list in `data/test/README.md`); few sugars
  questions (all 30 dishes are low).
- In the sheet you fill: `qid, question, lang, type, dish, nutrient, condition, allergen`. The
  converter (`foodkg.eval.sheet_to_jsonl`) **computes** `reference_verdict`, `reference_reason`
  and `reference_source` for level and suitability questions from `arab_dish_nutrients.csv` and
  `rules.csv`, and for allergen parts from the allergen table. You check what it computed.
