# Roles: four workstreams, four branches, one project

Final split, agreed on Nov 25 (DECISIONS.md D19, D22). Everyone owns a real piece of the
research and the result it produces; nobody's job is "the repository". **Each person's
complete plan is their playbook in [docs/members/](members/README.md).**

| # | Owner | Workstream | Branch | Owns the result | Playbook |
|---|---|---|---|---|---|
| 1 | **Jad** | **Data and knowledge graph**: Arab data, LLM extraction and USDA linking, calculator labels, the graph, passages, demo | `data-kg` | the graph and how good its extraction is | [1-jad-data-kg.md](members/1-jad-data-kg.md) |
| 2 | **Jouni** | **M1, the GNN**: FNDDS data, node features, R-GCN with level and link heads, baselines, error detection and repair | `m1-gnn` | RQ1 | [2-jouni-m1-gnn.md](members/2-jouni-m1-gnn.md) |
| 3 | **Moussa** | **M2 and the question path**: aliases and entity linking, path listing, the answer step, training questions, contrastive fine-tuning, retrieval baselines | `m2-retriever` | RQ2 | [3-moussa-m2-retriever.md](members/3-moussa-m2-retriever.md) |
| 4 | **Amen** | **Systems and evaluation**: the LLM wrapper, rules and test sets, the four systems, scoring, statistics, human study | `qa-eval` | RQ3 (the headline result) | [4-amen-systems-eval.md](members/4-amen-systems-eval.md) |

Members are numbered by workstream (Member 1 = workstream 1, …), matching the GitHub labels
`member-1` … `member-4` and the people codes `M1` … `M4`.

**Why this split**
- One owner per result: the graph, RQ1, RQ2, RQ3. Each owner also writes that part of the
  report and makes those slides, so nobody explains work they didn't do.
- Everyone builds something that learns or reasons: an LLM extraction pipeline (Jad), a GNN
  (Jouni), a contrastive retriever and the answer step (Moussa), the LLM, the four systems
  and the whole evaluation (Amen).
- Files never overlap ([ownership](#file-ownership)), so four branches never conflict; the
  parts meet only through the files in [DATA_CONTRACTS.md](DATA_CONTRACTS.md).
- Nobody waits: every workstream starts on Thu Nov 26 with a stand-in (toy graph, FNDDS-only
  graph, BM25, most-frequent levels) and swaps in the real piece when it lands.
- Fair load: the data-heavy first days are shared (everyone transcribes a quarter of the book
  recipes), and the person who trains the retriever and tunes the answer prompt sees no test
  question before the model is final (LEAKAGE rules 12, 20).

---

## Calendar (submission Mon Dec 14)

| Phase | Dates | Ends with |
|---|---|---|
| 1. Data and foundations | Thu Nov 26 – Sun Nov 29 | **Gate 1, Sun Nov 29, 8 pm** (captain Amen): numbers checked, recipes transcribed, extraction frozen, rules and test sets frozen (tag `gate1-data`), graph v0 builds, skeleton runs end to end |
| 2. First models | Mon Nov 30 – Thu Dec 3 | **Gate 2, Thu Dec 3, 8 pm** (captain Jad): M1 v1 on the joint graph, repaired graph v1, M2 stage 1, all four systems answer every test question, first results table; LLM decision |
| 3. Final runs | Fri Dec 4 – Tue Dec 8 | **Gate 3, Tue Dec 8, 8 pm** (captain Jouni): final M1 outputs (Fri Dec 4), final M2 checkpoints (Sun Dec 6), every run (Mon Dec 7), ratings, every table from a clean session (tag `gate3-results`). Only writing after this |
| 4. Report and slides | Wed Dec 9 – Mon Dec 14 | drafts Thu Dec 10 · reviewed Fri Dec 11 · polished Sat Dec 12 · rehearsal Sun Dec 13 · **submit Mon Dec 14** (captain Moussa, tag `v1.0`) |

Sync points between gates (merge to `main`, then everyone merges `main` into their branch):
**Thu Nov 26** (`foodkg.llm`, `usda_foods`, checked numbers), **Tue Dec 1** (first M1
embeddings to Moussa, first level predictions to Amen), **Fri Dec 4** (final M1 outputs) and
**Sun Dec 6** (final M2 checkpoints). Every hand-off with its fallback:
[COORDINATION.md §4](COORDINATION.md#4-every-hand-off-and-what-to-do-if-it-is-late); the
day-by-day table: [§5](COORDINATION.md#5-calendar-day-by-day).

---

## How we work in parallel

- **One long-lived branch per workstream** (`data-kg`, `m1-gnn`, `m2-retriever`, `qa-eval`).
  Commit there as often as you like. Open a PR to `main` whenever a hand-off is ready, and at
  least at every sync point and gate; CI must be green; **Create a merge commit** (D23).
- **After every merge to `main`, everyone runs `git merge origin/main` the same day.**
  Small, frequent merges never conflict; one big merge at the end always does.
- **Shared files** (`schema.py`, `levels.py`, `verdict.py`, `config.py`, `llm.py`,
  `configs/paths.yaml`, `docs/DATA_CONTRACTS.md`, `docs/LEAKAGE.md`, `pyproject.toml`) never
  change on a workstream branch: a short `shared/<topic>` branch, a tiny PR, two approvals,
  squash, delete the branch, tell the team.
- **Reviews follow the data:** the person who *uses* your output reviews your PRs, within
  24 hours: Jouni reviews Jad, Moussa reviews Jouni, Amen reviews Moussa, Jad reviews Amen.
  Two exceptions: Amen's **test-set PR** is reviewed by **Jouni** (Jad and Moussa must not see
  it); Moussa's **LU-check PR** (Thu) by **Jad** (it is Jad's file).
- **Gate captains** run the gate checklist in [GITHUB_SETUP.md](GITHUB_SETUP.md#part-b-gate-checklists-and-daily-habits)
  (fresh Colab, pytest, the gate's runs, the tag): Gate 1 → Amen, Gate 2 → Jad, Gate 3 →
  Jouni (he regenerates Amen's tables: an independent check), `v1.0` → Moussa. CI and the
  task board belong to everyone.
- **Daily:** a 3-line update in the team chat by 10 pm (done / next / blocked). Blocked for
  more than half a day? Use the fallback in COORDINATION.md and say so.
- **Done means:** code in `src/foodkg/` with a test, the script docstring and the folder
  README updated, the output file matches DATA_CONTRACTS.md, and the PR is merged.

Git, command by command: [GIT_WORKFLOW.md](GIT_WORKFLOW.md). AI agents: [AGENTS.md](../AGENTS.md).

---

## Everyone

- **Thu Nov 26 – Fri Nov 27, book recipes:** transcribe one quarter, then check another
  member's quarter line by line against the photos (how-to:
  [DATA_CONTRACTS.md, `arab_recipes`](DATA_CONTRACTS.md#3-raw-downloads-dataraw)).
  By photo (index and OCR in the OneDrive `P12-data` folder): Jad photos 1–7 (recipes 1–28),
  Jouni photos 8–14 (29–55), Moussa photos 15–22 (56–83), Amen photos 23–29 (84–104).
  Checks rotate: Jad checks Jouni's, Jouni checks Moussa's, Moussa checks Amen's, Amen checks Jad's.
- **Mon Dec 7 – Tue Dec 8, 2 pm:** rate 55 blinded answers of the final runs (traceability study).
- **Phase 4:** write your sections (Thu Dec 10), review the next member's (Fri Dec 11),
  polish (Sat Dec 12), rehearse (Sun Dec 13).

---

## File ownership

| Path | Owner |
|---|---|
| `data/manual/arab_dishes.csv`, `book_dishes.csv`, `arab_dish_nutrients.csv`, `allergen_map.csv`, `calc_link_overrides.csv`, `split.json` | Jad (Moussa adds `checked_by` on the 30 LU rows) |
| `data/manual/aliases.csv` | Moussa |
| `data/manual/rules.csv` | Amen (Jad checks it) |
| `data/test/` questions, consistency, unanswerable, `allergen_table.csv`; `data/dev/` | Amen (Jouni writes the allergen and two-constraint questions and the allergen table in the sheet) |
| `data/test/triples_labeled.csv`, `blind_answers_member1.csv` | Jad |
| `src/foodkg/schema.py`, `levels.py` | Jad (shared: changes by `shared/` PR) |
| `src/foodkg/verdict.py`, `config.py`, `llm.py` | Amen (shared: changes by `shared/` PR) |
| `src/foodkg/data/usda.py`, `calc.py`, `arab.py`, `src/foodkg/extraction/`, `src/foodkg/graph/build.py`, `io.py`, `passages.py` | Jad |
| `src/foodkg/data/fndds.py`, `src/foodkg/graph/to_pyg.py`, `src/foodkg/m1/` | Jouni |
| `src/foodkg/graph/paths.py`, `src/foodkg/m2/`, `src/foodkg/qa/` | Moussa |
| `src/foodkg/text_rag/`, `src/foodkg/systems/`, `src/foodkg/eval/` | Amen |
| scripts `01`, `03`, `03b`, `04` · `demo/` · `results/examples.md`, `results/graph/` | Jad |
| scripts `02`, `05`, `06`, `07` · `configs/m1.yaml` · `results/m1/` | Jouni |
| scripts `08`, `09`, `10` · `configs/m2.yaml` · `results/runs/retrieval_*` | Moussa |
| scripts `00`, `11`, `12` · `configs/llm.yaml`, `configs/eval.yaml` · `results/runs/`, `results/tables/`, `results/ratings/` | Amen |
| `.github/`, `tools/`, `docs/`, `AGENTS.md` | everyone, through PRs (your own playbook: you) |
| `results/figures/` | the figure's owner |
| `report/` | each section's owner (table in [report/README.md](../report/README.md)) |
