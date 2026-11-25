# P12: Learned Food and Health Knowledge Graph for Trustworthy Nutrition Advice

AUB · Advanced Machine Learning (CMPS 364) · Project 12 · Jad, Amen, Jouni, Moussa · due mid-December 2026

We answer nutrition questions about **Arab dishes**, in English or Arabic, such as
*"Is mujaddara OK for someone with diabetes?"* or *"هل يحتوي الحمص على السمسم؟"*, from a
**knowledge graph**, and every answer cites the graph facts it rests on.

Our deep learning contribution is **two models we train, evaluate and ablate ourselves**:

- **M1, a graph neural network (R-GCN).** Trained on thousands of USDA foods (FNDDS) and 71
  Arab dishes whose levels are calculated from recipes, it predicts an Arab dish's fat,
  saturated fat, sugars and salt levels from its ingredients, and is tested on 30 dishes a lab
  measured. It also finds, removes and adds ingredient facts the LLM extracted.
- **M2, a trained retriever.** A multilingual sentence encoder fine-tuned with a contrastive loss,
  plus M1's embeddings, that picks the 5 graph facts each question needs.

The LLM only writes the final answer from those 5 facts. We compare four systems (LLM only,
text RAG, untrained graph RAG, ours) on 200 human-written test questions.

> **Thesis:** a GNN and a trained retriever make graph-based answers about Arab dishes more
> accurate, consistent and traceable than a plain LLM or standard text retrieval.

```mermaid
flowchart LR
  S[Sources: AUB book recipes, LU lab tables, USDA, guidelines] --> X[LLM extraction]
  X --> M1["<b>M1 GNN</b>: levels, repair"]
  R[USDA FNDDS labeled foods] -->|trains| M1
  M1 --> KG[(Knowledge graph)]
  Q[Question EN/AR] --> M2["<b>M2 retriever</b>"]
  KG -->|candidate paths| M2
  M2 -->|top 5 facts| L[LLM] --> A[Cited answer]
  style M1 fill:#dbeafe,stroke:#2563eb
  style M2 fill:#dbeafe,stroke:#2563eb
```

**Data in one line:** train on calculated labels (USDA FNDDS foods + 71 dishes from the AUB
1970 book), test on measured ones (30 dishes analysed by the Lebanese University).
Sources, links and licences: [docs/DATASETS.md](docs/DATASETS.md). The final pre-build check
of every source and decision: [docs/VALIDATION.md](docs/VALIDATION.md).

---

## Start here

1. **Read [docs/PROJECT.md](docs/PROJECT.md)** (10 minutes): what we build, why, and how we test it.
2. **Find your role in [docs/ROLES.md](docs/ROLES.md)**: your files, your tasks week by week, your hand-offs.
3. **Read [CONTRIBUTING.md](CONTRIBUTING.md)** (5 minutes): branches, pull requests, reviews.
4. **Set up your machine with [docs/COLAB.md](docs/COLAB.md)** and run `python scripts/00_check_env.py`.
5. Before you write or read a file someone else makes, check its format in **[docs/DATA_CONTRACTS.md](docs/DATA_CONTRACTS.md)**.
6. Before you train or evaluate anything, read **[docs/LEAKAGE.md](docs/LEAKAGE.md)**.

Every folder has its own `README.md` that says what lives there, who owns it, and how to work in it.

### Where do I start, by role?

| You are | Start in | First tasks (week 1) |
|---|---|---|
| **Member 1**, data | [`data/manual/`](data/manual/README.md), [`src/foodkg/extraction/`](src/foodkg/extraction/README.md), [`src/foodkg/graph/`](src/foodkg/graph/README.md) | check the LU and book numbers, recipes sheet, extraction, USDA linking, allergen map, graph v0 |
| **Member 2**, M1 | [`src/foodkg/data/`](src/foodkg/data/README.md), [`src/foodkg/m1/`](src/foodkg/m1/README.md) | USDA + FNDDS prep (early!), calculator labels, node features, PyG graph, baselines, first R-GCN run |
| **Member 3**, M2 | [`src/foodkg/qa/`](src/foodkg/qa/README.md), [`src/foodkg/m2/`](src/foodkg/m2/README.md), `src/foodkg/llm.py` | LLM wrapper (day 0), aliases, entity linking, path listing, question templates, answer step, skeleton |
| **Member 4**, evaluation | [`data/test/`](data/test/README.md), [`src/foodkg/systems/`](src/foodkg/systems/README.md), [`src/foodkg/eval/`](src/foodkg/eval/README.md) | rules + verdict guide, 200 test questions, sheet → JSONL converter, LLM-only system, skeleton, tag `gate1-data` |

---

## Repository map

```
ML_project_cmps_364/
├── README.md               you are here
├── CONTRIBUTING.md         how we work: branches, PRs, reviews, Colab + git
├── docs/                   the project's documentation (start with docs/README.md)
│   ├── PROJECT.md          the whole project in plain language
│   ├── ROLES.md            owners, weekly tasks, hand-offs
│   ├── DATASETS.md         every source: link, version, licence, what we take
│   ├── VALIDATION.md       the final check of sources and plan (Nov 25)
│   ├── DATA_CONTRACTS.md   every file: path, owner, columns, readers
│   ├── LEAKAGE.md          the rules that keep our results valid
│   ├── COLAB.md            running on Colab, Kaggle or a laptop
│   ├── DECISIONS.md        decision log and open questions
│   └── GITHUB_SETUP.md     repository admin and gate-day checklist
├── configs/                settings: paths (where every file lives), m1, m2, llm, eval
├── data/
│   ├── manual/             hand-made CSVs: dishes, book dishes, nutrients, allergen map, aliases, rules, split
│   └── test/               the two hand-made test sets (frozen at tag gate1-data)
├── src/foodkg/             the Python package
│   ├── config.py           path("name") and load_config("m1"): no hard-coded paths
│   ├── schema.py           ids, relations, edge_id(), validate_edge()        (Member 1)
│   ├── levels.py           grams per 100 g → low / medium / high            (Member 1)
│   ├── verdict.py          the one verdict rule and verdict vocabulary       (Member 4)
│   ├── llm.py              the shared LLM wrapper with disk cache            (Member 3, to write)
│   ├── data/               USDA, FNDDS, Arab tables; the recipe calculator   (Members 2, 1)
│   ├── extraction/         LLM ingredient extraction + USDA linking          (Member 1)
│   ├── graph/              build the graph, PyG conversion, path listing     (Members 1, 2, 3)
│   ├── m1/                 the GNN, its baselines, error detection, repair   (Member 2)
│   ├── m2/                 training questions, rankers, retriever training   (Member 3)
│   ├── qa/                 entity linking, retrieval, prompt, answer step    (Member 3)
│   ├── text_rag/           passage index for the text RAG system             (Member 3)
│   ├── systems/            the four systems + ablations + oracle             (Member 4)
│   └── eval/               scoring, bootstrap CIs, McNemar, tables           (Member 4)
├── scripts/00..12 (+03b)   one script per pipeline step, run in order
├── notebooks/              thin Colab launchers (no logic lives here)
├── demo/                   Gradio demo                                       (Member 1, week 3)
├── tests/                  pytest; CI runs it on every pull request
├── results/                run files, metrics and tables (committed)
├── report/                 report and slides
└── tools/                  GitHub setup script and the task list
```

Large, licensed or generated files (USDA downloads, book photos and typed recipes, the graph,
checkpoints, the LLM cache) live in the shared Drive folder **`P12-data`**, never in git.
`configs/paths.yaml` says where each one goes; code gets it with `foodkg.config.path("name")`.

---

## The pipeline

Run in order from the repository root, e.g. `python scripts/04_build_graph.py --seed 0`.
Full details per script: [scripts/README.md](scripts/README.md).

| # | Script | Does | Reads → writes | Owner | Due |
|---|---|---|---|---|---|
| 00 | `00_check_env.py` | checks Python, package, configs, GPU, data folder | — | 4 | ready |
| 01 | `01_prepare_usda.py` | SR Legacy (+ FNDDS ingredient values) → one table by NDB number | `usda_raw_dir` → `usda_foods` | 2 | Thu Nov 26 |
| 02 | `02_prepare_recipes.py` | FNDDS foods: ingredient ids, levels, split | `fndds_raw_dir` → `fndds_dishes` | 2 | Fri Nov 27 |
| 03 | `03_extract_arab.py` | LLM extraction + USDA linking | `arab_recipes` → `arab_extracted`, `usda_links` | 1 | gate 1 |
| 03b | `03b_calc_values.py` | recipe calculator: training labels + baseline | book lines → `calc_values` | 2 | gate 1 |
| 04 | `04_build_graph.py` | the knowledge graph (v0) | manual CSVs + 01–03b → `nodes`, `edges` | 1 | gate 1 |
| 05 | `05_node_features.py` | e5-small name embeddings + USDA values | `nodes` → `node_features` | 2 | gate 1 |
| 06 | `06_train_m1.py` | M1 + baselines (main, CV, Arab-only) | graph → `m1_model`, `m1_node_embeddings`, metrics | 2 | gates 1–3 |
| 07 | `07_detect_repair.py` | out-of-fold triple scores, repair, predicted levels | → `m1_triple_scores`, `edges_repaired`, `m1_level_predictions` | 2 | gates 2–3 |
| 08 | `08_gen_m2_data.py` | training questions (training dishes only) | graph → `m2_train`, `m2_val` | 3 | gate 2 |
| 09 | `09_train_m2.py` | M2 stage 1 (encoder) and stage 2 (+ M1) | → `m2_encoder`, `m2_fusion` | 3 | gates 2–3 |
| 10 | `10_eval_retrieval.py` | RQ2: Recall@5 for 4 rankers | → `retrieval_run` | 3 | gate 3 |
| 11 | `11_run_systems.py` | the 4 systems, ablations, oracle | test sets → `run_file` | 4 | gates 2–3 |
| 12 | `12_make_tables.py` | every results table | results → `tables_dir` | 4 | gate 3 |

### Walking skeleton (due Sat Nov 28, Members 3 + 4)

Ten dishes run end to end with stand-ins: most-frequent levels instead of M1, BM25 instead
of M2, but the **real** answer step and the **real** scorer. Every later piece replaces a
stand-in, so the parts never meet for the first time at the deadline. Use the toy graph in
[`tests/fixtures/toy_graph/`](tests/fixtures/README.md) until graph v0 exists.

---

## Timeline and gates

| Week | Dates | Goal |
|---|---|---|
| 1 | Nov 25–28 | numbers checked, recipes typed, USDA + FNDDS prepared, extraction, graph v0, rules, 200 test questions, skeleton |
| **Gate 1** | **Sat Nov 28** | **test set frozen (tag `gate1-data`); 10-dish skeleton runs end to end** |
| 2 | Nov 29–Dec 1 | M1 trained, triples scored and repaired, 200 triples labeled, retriever v1, all four systems answer |
| **Gate 2** | **Tue Dec 1** | **full pipeline runs end to end; last moment to switch the LLM** |
| 3 | Dec 2–8 | 3 seeds for M1 and M2, all runs, ablations, ratings, tables, demo, examples |
| **Gate 3** | **Tue Dec 8** | **results frozen (tag `gate3-results`); only writing after this** |
| 4 | from Dec 9 | report, slides, rehearsals (Dec 13, 14), tag `v1.0`, submit |

Gate 1 moved from Tue Nov 24 to Sat Nov 28 with the data plan (docs/DECISIONS.md D13).
If time runs short, cut in this order: consistency test → "may contain" completion →
with/without FNDDS → the FNDDS hold-out evaluation. Both trained models, their baselines,
level prediction on the 30 measured dishes and the four-system comparison always stay.

---

## Quick start

**Laptop** (data work, tests, tables):
```bash
git clone https://github.com/amen6/ML_project_cmps_364.git && cd ML_project_cmps_364
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q
python scripts/00_check_env.py
```

**Colab** (training, LLM): see [docs/COLAB.md](docs/COLAB.md). In short:
```python
from google.colab import drive, userdata
drive.mount('/content/drive')
token = userdata.get('GH_TOKEN')
!git clone -q https://{token}@github.com/amen6/ML_project_cmps_364.git /content/repo
%cd /content/repo
!pip install -q -e ".[gnn,llm,dev]"
import sys; sys.path.insert(0, "/content/repo/src")   # lets this notebook import foodkg now
!python scripts/00_check_env.py
```

## How we work (summary)

Branch → small PR → CI green → your review partner approves → squash and merge. Nobody
pushes to `main`. Only edit files you own. No data, weights or secrets in git. Details in
[CONTRIBUTING.md](CONTRIBUTING.md).

## Responsible use

The system gives general, traceable nutrition information, **not medical advice**. It stores
no personal health data: a condition or allergy is given in the question only. Allergen
answers are treated as high-risk: with no supporting fact the system says it does not know,
and M1's predictions are always shown as predicted. Allergen groups follow EU Annex II
exactly (pine nuts, for example, are not in the "nuts" group); the demo says so.
