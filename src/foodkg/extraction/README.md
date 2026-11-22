# foodkg.extraction: LLM ingredient extraction and USDA linking (Member 1)

Reads each typed Arab recipe and produces its ingredient list, each ingredient linked to a
USDA SR Legacy food. **This is where errors enter the graph** (a missed ingredient, a wrong
USDA match), and M1 is built to catch them.

| Planned module | Does |
|---|---|
| `prompt.py` | the extraction prompt (versioned: `PROMPT_VERSION = "v1"`), asking for JSON: ingredient, quantity, unit, grams if given, and an **evidence quote** copied from the recipe |
| `extract.py` | run the prompt through `foodkg.llm` on every recipe; validate the JSON; write `arab_extracted` |
| `usda_link.py` | for each ingredient mention: top 5 SR Legacy candidates by rapidfuzz + embedding similarity, the LLM picks one; write `usda_links` with `fdc_id` and `link_score` |

Inputs: `arab_recipes` (Drive), `arab_dishes`, `usda_foods`. Outputs: `arab_extracted`,
`usda_links` (formats in [docs/DATA_CONTRACTS.md §4](../../../docs/DATA_CONTRACTS.md#4-processed-files-dataprocessed)).
Script: `scripts/03_extract_arab.py`.

## Steps

1. Write the prompt; try it on 5 recipes; fix; then run on all.
2. Link to USDA; spot-check 20 links by eye.
3. **Freeze** at the end of week 1: no fixing triples by hand afterwards. M1 is evaluated on
   catching exactly these errors, and Member 1 labels 200 of them in week 2.

## Watch out

- Use `foodkg.llm` (same model, temperature 0, disk cache). Never call a different model.
- Keep the evidence quote verbatim: labeling triples is a quick check against it.
- Note whether recipes give grams or household measures (the calculator baseline needs grams).
