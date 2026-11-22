# data/: the small, hand-made data we commit

| Folder | What | Owner | Frozen |
|---|---|---|---|
| [`manual/`](manual/README.md) | hand-made inputs: dish list, nutrient values, allergen map, aliases, rules, the 70/30 split | 1 (aliases: 3, rules: 4) | `split.json` at gate 1 |
| [`test/`](test/README.md) | the two hand-made test sets | 4 (triple labels and blind answers: 1) | at tag `gate1-data` (labels in week 2) |

**Everything large, licensed or generated is NOT here.** It lives in the shared Drive folder
`P12-data` (`raw/`, `processed/`, `graph/`, `artifacts/`, `m2_data/`, `llm_cache/`).
`configs/paths.yaml` names every file and [docs/DATA_CONTRACTS.md](../docs/DATA_CONTRACTS.md)
describes it. CI rejects data and weight files and anything over 2 MB.

Drive layout (`P12-data/`):
```
raw/            downloads and book photos; never edited (USDA, Recipe1M+, RecipeNLG, arab_recipes.csv)
processed/      outputs of scripts 01-03, plus passages.jsonl
graph/          nodes.csv, edges.csv, node_features.pt, M1 scores, edges_repaired.csv, level predictions
artifacts/      checkpoints: m1/seed{k}/, m1/cv/fold{f}/, m2/seed{k}/, text_rag/
m2_data/        generated M2 training questions
llm_cache/      the LLM wrapper's disk cache
```
