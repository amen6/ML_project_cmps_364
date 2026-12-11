# foodkg.extraction: LLM ingredient extraction and USDA linking (Member 1)

Reads each Arab recipe (a typed AUB-book recipe, or an LU ingredient list) and produces its
ingredient list, each ingredient linked to a USDA food by NDB number. **This is where errors enter the graph** (a missed ingredient, a wrong
USDA match), and M1 is built to catch them.

| Module (written and tested) | Does |
|---|---|
| `prompt.py` | the prompts (versioned: `PROMPT_VERSION = "v2"`; v1 showed the grams on each book line, which Qwen copied into its evidence): book recipe (the LLM names each line's food; grams and `line_no` stay with the code), LU list (split by the DATA_CONTRACTS §3 conventions), the retry suffix, the linking prompt; JSON only, with an **evidence quote** per mention |
| `extract.py` | `recipes_from_sheet`, `run` (batched through `foodkg.llm.generate`, `max_new_tokens` 1536; one retry with the problems listed; kept as is and logged if still wrong), `problems`, `extract`; sub-recipe lines built in code. Tests: `tests/test_extract.py` (fake LLM) |
| `usda_link.py` | `Linker` (v2): search over the USDA foods that can be ingredients (no baby, fast, restaurant, snack, breakfast-cereal, processed-meat foods); Arabic names searched under their English name (`SYNONYMS`) and bare generic words under their common form (`COMMON_FORMS`); lexical score = mean of token_set_ratio and the main-name ratio on singular words; top 20 lexical + top 10 e5 cosine (+ 3 spices for a spice word), best 10 to the LLM (0 = none); exact description match skips the LLM. v1 (WRatio, 5 shown) missed the right food for tahini, rice, burghol and more. `run` → `usda_links`; `spot_check` (J14), `linked_foods` (J18). Tests: `tests/test_usda_link.py` |
| `quality.py` | `sample_triples(edges, n=200, seed=42)`, `triples_sheet` (the sheet "P12 triples", 50 rows marked for a second labeler), `double_sheet` (those 50 alone, no first labels in it), `import_labels` (the exports → `triples_labeled`; only the label cells are taken from them), `check_labeled`, `agreement` (Cohen's kappa), `summarize(triples_labeled)` → precision, error types, by split, agreement (script 12); `replacements_sheet`, `count_fixed` (J27). Script `04b_triples_sheet.py`. Tests: `tests/test_quality.py` |

Recipes are keyed by `recipe_id` (`book:<no>` or `lu:<slug>`): test dishes have two (their LU
list feeds the graph, their book recipe only the calculator). Full task specs: Jad's playbook
([docs/members/1-jad-data-kg.md](../../../docs/members/1-jad-data-kg.md), J13–J14, J21).

Inputs: `arab_recipes` (Drive), `arab_dishes`, `book_dishes`, `usda_foods`. Outputs: `arab_extracted`,
`usda_links` (formats in [docs/DATA_CONTRACTS.md §4](../../../docs/DATA_CONTRACTS.md#4-processed-files-dataprocessed)).
Script: `scripts/03_extract_arab.py`.

## Steps

1. Write the prompt; try it on 5 recipes; fix; then run on all.
2. Link to USDA; spot-check 20 links by eye.
3. **Freeze** at gate 1: no fixing triples by hand afterwards. M1 is evaluated on catching
   exactly these errors, and Member 1 labels 200 of them in phase 2. Fixes the calculator needs
   go to `calc_link_overrides.csv`, never here (LEAKAGE rule 18).

## Watch out

- Use `foodkg.llm` (same model, temperature 0, disk cache). Never call a different model.
- Keep the evidence quote verbatim: labeling triples is a quick check against it.
- Book recipes give grams per line (checked on the photos): keep `line_no` so the calculator
  can join the link to the grams.
- LU lists: follow the conventions in DATA_CONTRACTS §3 (accompaniments count, "A and/or B"
  gives both, "optional X" is flagged). Run on all 101 dishes, test dishes included.
