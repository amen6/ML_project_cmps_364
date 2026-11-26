# foodkg.extraction: LLM ingredient extraction and USDA linking (Member 1)

Reads each Arab recipe (a typed AUB-book recipe, or an LU ingredient list) and produces its
ingredient list, each ingredient linked to a USDA food by NDB number. **This is where errors enter the graph** (a missed ingredient, a wrong
USDA match), and M1 is built to catch them.

| Planned module | Does |
|---|---|
| `prompt.py` | the extraction prompt (versioned: `PROMPT_VERSION = "v1"`), asking for JSON: mention, `line_no`, grams if given, `optional`, sub-recipe reference, and an **evidence quote** copied from the recipe |
| `extract.py` | run the prompt through `foodkg.llm` on every recipe; validate the JSON; write `arab_extracted` |
| `usda_link.py` | for each ingredient mention: top 5 `usda_foods` candidates by rapidfuzz + embedding similarity, the LLM picks one; write `usda_links` with `ndb` and `link_score` |
| `quality.py` | `sample_triples(edges, n=200, seed=42)` for labeling; `summarize(triples_labeled)` → precision and error types (script 12 makes the table) |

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
