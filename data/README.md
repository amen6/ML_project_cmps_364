# data/: the small, hand-made data we commit

| Folder | What | Owner | Frozen |
|---|---|---|---|
| [`manual/`](manual/README.md) | hand-made inputs: the 101 dishes, the AUB book's 104 dishes, published nutrient values (LU, AUB), allergen map, aliases, rules, calculator link fixes, the split (30 test / 71 train) | 1 (aliases: 3, rules: 4) | `split.json` at gate 1 |
| [`test/`](test/README.md) | the two hand-made test sets, and the allergen table behind the allergen references | 4 (questions also 2; triple labels and blind answers: 1) | at tag `gate1-data` (labels in phase 2) |
| [`dev/`](dev/README.md) | 20 development questions about **training** dishes (not secret, never reported) | 4 | Sat Nov 28 |

**Everything large, licensed or generated is NOT here.** It lives in the shared Drive folder
`P12-data` (`raw/`, `processed/`, `graph/`, `artifacts/`, `m2_data/`, `llm_cache/`).
`configs/paths.yaml` names every file and [docs/DATA_CONTRACTS.md](../docs/DATA_CONTRACTS.md)
describes it; [docs/DATASETS.md](../docs/DATASETS.md) says where each download comes from.
CI rejects data and weight files and anything over 2 MB.

Drive layout (`P12-data/`):
```
raw/            never edited: usda_sr_legacy/, fndds_2021_2023/, fndds_ars/, book_photos/, arab_recipes.csv
processed/      outputs of scripts 01-03b (usda_foods, fndds_dishes, fndds_excluded, arab_extracted,
                usda_links, calc_values), plus passages.jsonl
graph/          nodes.csv, edges.csv, node_features.pt, M1 scores, edges_repaired.csv, level predictions
artifacts/      checkpoints: m1/seed{k}/, m1/cv/fold{f}/, m2/seed{k}/, text_rag/
m2_data/        generated M2 training questions
llm_cache/      the LLM wrapper's disk cache
```
