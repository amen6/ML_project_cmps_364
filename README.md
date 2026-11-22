# P12: Food and Health Knowledge Graph

Answers food and health questions (in English or Arabic) about Arab dishes from a knowledge graph. Every answer cites the graph facts it used. The project trains two models:

- **M1, a graph neural network (R-GCN).** It predicts each dish's nutrient levels, finds and removes wrong ingredient facts, and proposes missing ones ("may contain").
- **M2, a retriever.** It ranks the candidate graph paths for a question and gives the top 5 to the LLM.

We compare four systems: LLM only, text RAG, graph RAG with an untrained retriever, and ours.

## Repository layout

```
configs/            settings (paths, m1, m2, llm)
data/manual/        hand-made CSVs: dishes, nutrients, allergen map, aliases, rules
data/test/          frozen test sets (frozen at tag gate1-data)
data/graph/         generated graph (not in git; on Drive)
src/foodkg/
  schema.py         shared ids and edge_id()           (Member 1)
  levels.py         nutrient cutoffs per 100 g         (Member 1)
  verdict.py        the one verdict rule               (Member 4)
  data/ extraction/ graph/build.py                     (Member 1)
  m1/ graph/to_pyg.py data/usda.py data/recipe1m.py    (Member 2)
  m2/ qa/ text_rag/ graph/paths.py llm.py              (Member 3)
  systems/ eval/                                       (Member 4)
scripts/00..12      one script per pipeline step, run in order
demo/               Gradio demo (Member 1)
tests/              pytest tests (CI runs them on every pull request)
results/            run files and tables
report/             report and slides
```

Large files (Recipe1M+, USDA, model weights, the LLM cache) live in the shared Drive folder `P12-data`. Never commit them to git.

## Pipeline

| Step | Script | Owner |
|---|---|---|
| USDA foods | `01_prepare_usda.py` | 2 |
| Recipe1M+ dishes | `02_prepare_recipes.py` | 2 |
| Arab extraction | `03_extract_arab.py` | 1 |
| Build graph | `04_build_graph.py` | 1 |
| Node features | `05_node_features.py` | 2 |
| Train M1 | `06_train_m1.py` | 2 |
| Detect and repair | `07_detect_repair.py` | 2 |
| M2 training data | `08_gen_m2_data.py` | 3 |
| Train M2 | `09_train_m2.py` | 3 |
| Retrieval eval | `10_eval_retrieval.py` | 3 |
| Run systems | `11_run_systems.py` | 4 |
| Tables | `12_make_tables.py` | 4 |

## Quick start (Colab)

```python
from google.colab import drive, userdata
drive.mount('/content/drive')
token = userdata.get('GH_TOKEN')   # your fine-grained token, saved in Colab Secrets
!git clone https://{token}@github.com/amen6/ML_project_cmps_364.git
%cd ML_project_cmps_364
!pip install -q -e ".[gnn,llm,dev]"
!pytest -q
```

## How we work

See [CONTRIBUTING.md](CONTRIBUTING.md). In short: branch, open a small pull request, get CI green, and have your review partner approve it. Nobody pushes to `main` directly.
