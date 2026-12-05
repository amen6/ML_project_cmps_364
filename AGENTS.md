# AGENTS.md: instructions for AI coding agents

For Claude Code, Codex, Copilot, Cursor, Gemini or any other agent working in this
repository. Humans: this is also the shortest summary of the rules.

You are helping **one member** of a four-person team build AUB CMPS 364 Project 12: a food and
health knowledge graph of Arab dishes with two trained models (M1, a graph neural network; M2,
a trained retriever) and a question-answering system on top. Due **Mon Dec 14, 2026**.
The plan is fixed; your job is to build exactly the part your member owns, the way their
playbook says, without breaking anyone else's part.

---

## 1. First: find out who you work for

Run `git branch --show-current`.

| Branch | Member | Their playbook (read all of it) |
|---|---|---|
| `data-kg` | Member 1, **Jad**: data and knowledge graph | [docs/members/1-jad-data-kg.md](docs/members/1-jad-data-kg.md) |
| `m1-gnn` | Member 2, **Jouni**: M1, the GNN | [docs/members/2-jouni-m1-gnn.md](docs/members/2-jouni-m1-gnn.md) |
| `m2-retriever` | Member 3, **Moussa**: M2 and the question path | [docs/members/3-moussa-m2-retriever.md](docs/members/3-moussa-m2-retriever.md) |
| `qa-eval` | Member 4, **Amen**: systems and evaluation | [docs/members/4-amen-systems-eval.md](docs/members/4-amen-systems-eval.md) |
| `shared/<topic>` | the member who made it | a small change to a shared file ([§6](#6-shared-files)) |
| `main` or anything else | unknown | **do not edit.** Ask the human which member they are, then `git checkout <their branch>` |

Then read, in this order, before you write any code:
1. the member's playbook (whole page: it lists every task, input, output and deadline);
2. [docs/LEAKAGE.md](docs/LEAKAGE.md) (what must never reach training, tuning or prompts);
3. the sections of [docs/DATA_CONTRACTS.md](docs/DATA_CONTRACTS.md) for every file the task reads or writes;
4. the `README.md` of every folder you will touch, and the docstring of the script you will wire;
5. the config the task uses (`configs/*.yaml`).

## 2. Hard rules (a pull request that breaks one is rejected)

1. **Never commit to `main` and never push to `main`.** Work on the member's branch. Never
   force-push. Never rewrite history that is already pushed.
2. **Only edit files the member owns** ([docs/ROLES.md, file ownership](docs/ROLES.md#file-ownership)).
   A bug in someone else's file → write it up as an issue for the human to post, don't fix it.
3. **Leakage** ([docs/LEAKAGE.md](docs/LEAKAGE.md)). In code terms:
   - The 30 test dishes are `split.json["test"]`. Their levels never reach any M1 training
     run (main, CV, baselines). They never appear in M2 training or validation questions.
   - Test questions (`data/test/questions.jsonl`, `consistency.jsonl`, `unanswerable.jsonl`,
     `allergen_table.csv`) are never used for training, tuning, prompts, templates or
     thresholds. **If you work for Member 3 (branch `m2-retriever`) before Sun Dec 6, or for
     Member 1 before their blind answers are in, those files must not be on disk**: run
     `bash tools/hide_test_set.sh status` and, if it says nothing is hidden, stop and tell the
     human to run `bash tools/hide_test_set.sh member3` (or `member1`). Never open, grep,
     list or summarise `data/test/` or `results/runs/` for Member 3 before that date.
   - Dish nutrient levels are labels, never message-passing edges: filter M1's graph with
     `foodkg.schema.in_gnn_graph()`.
   - M2 uses only `m1_node_embeddings` of the main M1 run, seed 0. Never a CV fold.
   - FNDDS gram weights and FNDDS food nutrient values are never M1 inputs.
   - Tuning (grids, thresholds, early stopping, prompt wording) uses validation data,
     injected corruptions or questions about **training** dishes only.
   - Error-detection scores come from the 5-fold model that did not train on that triple.
4. **Use the shared code; never re-implement it.** Ids from `foodkg.schema`, levels from
   `foodkg.levels`, verdicts from `foodkg.verdict`, every path from `foodkg.config.path("name")`,
   the LLM only through `foodkg.llm` (never another model or API), the graph only through
   `foodkg.graph.io.load_graph`.
5. **No data in git:** no datasets, model weights, book photos, book text, OCR text, tokens or
   API keys. Large or generated files go to the Drive folder through `foodkg.config.path`.
   CI rejects files over 2 MB and `.pt .parquet .zip .jpg` and similar.
6. **Logic lives in `src/foodkg/`.** Scripts in `scripts/` only parse arguments and call package
   functions. Notebooks only run scripts.
7. **Every script** takes `--seed`, sets the seeds of `random`, `numpy` and `torch`, prints what
   it wrote with row counts, and (if it runs longer than a few minutes) checkpoints to Drive
   and supports `--resume`.
8. **Tests:** anything another member depends on gets a pytest in `tests/`. Tests run without a
   GPU, Drive, internet or torch: use `pytest.importorskip("torch")`, the toy graph in
   `tests/fixtures/toy_graph/`, tiny fixtures you add, and a fake LLM. Never real data.
   A test that reads `data/test/` must skip when the file is absent (Member 3's clone hides it).
9. **Before every commit:** `ruff check src tests scripts demo` and `pytest -q` pass. Python
   3.10+, line length 100.
10. **Keep the docs true in the same commit:** the script's docstring, the folder's
    `README.md`, and (for a new or changed file format) `docs/DATA_CONTRACTS.md` and
    `configs/paths.yaml`, which are shared files ([§6](#6-shared-files)).
11. **No extra scope.** Build what the playbook says. No extra models, datasets, dashboards,
    dependencies or refactors of other people's code. If something seems missing, say so to
    the human; don't add it.
12. **Free Colab T4 (16 GB):** one GPU job per session; batch sizes from the configs; the LLM in
    4-bit; checkpoints every 10 epochs.
13. **Honest results:** level results always show accuracy and macro-F1 next to the
    most-frequent baseline; every model result sits next to its baselines; negative results
    are reported as measured. Never drop a run because it looks bad.

## 3. How to do one task

### When the human says "let's start" (or names no task)

Do this every session, in order, and never skip a step:

1. **Check the setup** and fix what is missing, with the human for the parts only they can do:
   on the member's branch (§1); `git fetch origin && git merge origin/main`;
   `pip install -e ".[dev]"` worked; `pytest -q` passes; for Member 1 (before Mon Nov 30) and
   Member 3 (before Sun Dec 6), `bash tools/hide_test_set.sh status` shows the files hidden.
   The playbook's **Setup** section lists the rest (Colab token, Drive shortcut).
2. **Find what is already done.** Run `gh issue list --label member-N --state all`
   (N = the member number) if `gh` works; a closed issue is a finished task. Also look at what
   exists: merged code on `main`, files on Drive (`python scripts/00_check_env.py`). If you
   cannot tell, ask the human once: "Which of tasks X1–X5 are done?"
   Then read the **Later decisions** table in [docs/DECISIONS.md](docs/DECISIONS.md): every row
   that says **on behalf of <your member>** is work someone else did in their place. Tell the
   human about each new one first and do the follow-up the row names (often a `git pull`).
3. **Catch up before today.** Get today's date (`date`). Every playbook task has a day. List
   **every unfinished task dated today or earlier**, oldest first: missed days come first,
   then today's. A missed hand-off is urgent: say who is waiting for it (the playbook's
   "What others need from you" table) and draft a one-line message telling them when it will
   come. Mark which tasks are code and which need the human. Then start the oldest one.
4. **Tasks the human must do by hand** (downloads, sharing a folder or sheet, checking numbers
   against a paper or photo, typing recipes, writing or labeling test data, approving or
   merging a PR, running a GPU job in Colab, posting a message to the team): don't skip them
   and don't pretend to do them. Give the steps from the playbook **one at a time**, with every
   link, command and file name, wait until the human says it is done, check the result
   yourself where you can (a file exists, row counts, tests pass), then go on.
5. **A task waits on another member's output** (the playbook's "What you need from others"
   table says who): check whether it has landed (merged on `main`, or the file on Drive). If not,
   **do not build your own version of their part, guess their output, or edit their files.**
   Tell the human: "this needs <name>'s <output>; ask <name> to finish <task id/issue title>",
   and draft that message. Only if the table gives a fallback ("If late") may you use it, and
   say that you are using it. Then go to the next task that is not blocked.
6. **Never mark a task done for the human.** When a task is finished, remind them to close its
   issue (or to write `Closes #N` in the PR) and to post the hand-off message the playbook gives.
7. Before the session ends: everything committed and pushed, and the 3-line daily update
   drafted for the team chat ([COORDINATION.md §3](docs/COORDINATION.md#3-daily-update-by-10-pm)).

### GitHub issues and pull requests

Every playbook task is a GitHub issue with the same title, labelled `member-N` and given a gate
milestone. Use the GitHub CLI (`gh`; if `gh auth status` fails, ask the human to run
`gh auth login` once):
- **Read freely:** `gh issue list --label member-N --state all`, `gh issue view <n>`,
  `gh pr list`, `gh pr view <n>`, `gh pr checks <n>`.
- **With the human's OK only:** commenting on an issue or PR, opening a PR
  (`gh pr create --base main --head <branch> --fill`), adding a reviewer or label.
- **Never:** closing or reopening issues, merging, approving, or creating new issues on your
  own. Issues close through `Closes #N` in a merged PR, or the human closes them. A bug in
  another member's file: draft the issue text (Bug template) for the human to post.

### Work only from the documents and the request

- Do what the playbook task says and what the human asks in this session, nothing more. No
  extra features, files, refactors, "improvements", models, datasets or dependencies.
- Every number, threshold, file name, column, id and date comes from the docs or the configs.
  If one is missing, ask the human (§4); never invent it, and never fill data by guessing
  (a value nobody measured stays empty).
- If the human asks for something that conflicts with the docs (another member's file, a
  test question for Member 3, a change to a frozen file, skipping a check), say which rule it
  breaks and who to ask, before doing anything.
- If a playbook step looks wrong or impossible, stop and say so; don't work around it silently.

### Doing the task

1. Take the next task in the playbook (tasks are numbered, e.g. `J5`, and ordered; each says
   what it needs first). Its **Issue** line is the exact title of the GitHub issue.
2. Start of session: `git fetch origin && git checkout <branch> && git merge origin/main`.
3. Read the contracts of its inputs and outputs. Build on the toy graph or a small fixture first.
4. Write the module in `src/foodkg/...`, its tests in `tests/`, then wire the script.
5. `ruff check src tests scripts demo && pytest -q`.
6. Commit small and often: `git add <the files you changed>` (never `git add -A` without
   looking at `git status`), message `<area>: <what changed>`, e.g. `graph: load_graph()`.
7. Push your branch. When a hand-off in the playbook is ready (or at a sync point or gate),
   tell the human to open a pull request with the template; the reviewer is named in the
   playbook.
8. GPU or data runs happen in Colab ([docs/COLAB.md](docs/COLAB.md)); if you cannot run them,
   give the human the exact commands and what the output should look like.

## 4. When something is unclear

Look in this order: the playbook → `docs/DATA_CONTRACTS.md` → the folder README → the script
docstring → `docs/DECISIONS.md` → `docs/PROJECT.md` → `configs/*.yaml`.
If it is still open, take the simplest option that fits those documents, write it under
**"Decisions I made"** in the PR description, and tell the human. If the choice changes a
file another member reads, it is a shared change ([§6](#6-shared-files)). Never invent a
number: values come from the sources, the configs or the playbook.

## 5. Commands you will need

```bash
pip install -e ".[dev]"                          # laptop: core + tests (add extras on Colab)
ruff check src tests scripts demo && pytest -q   # before every commit
python scripts/00_check_env.py                   # is this machine ready?
python scripts/NN_name.py --help                 # options of a script
bash tools/hide_test_set.sh status               # are the test files hidden here?
```

Colab session cells: [docs/COLAB.md §2](docs/COLAB.md#2-start-of-every-colab-session).
Git, step by step (including Colab and fixing mistakes): [docs/GIT_WORKFLOW.md](docs/GIT_WORKFLOW.md).
Who hands what to whom, and what to do when something is late: [docs/COORDINATION.md](docs/COORDINATION.md).

## 6. Shared files

`src/foodkg/schema.py`, `levels.py`, `verdict.py`, `config.py`, `llm.py`,
`configs/paths.yaml`, `docs/DATA_CONTRACTS.md`, `docs/LEAKAGE.md`, `pyproject.toml`.
Never change them on a workstream branch. Make a short branch from `main`:

```bash
git fetch origin && git checkout -b shared/<topic> origin/main
# the small change + its test
git push -u origin shared/<topic>     # PR: two approvals, squash-merge, delete the branch
```

## 7. Where things are

| What | Where |
|---|---|
| The project in one page | [docs/PROJECT.md](docs/PROJECT.md) |
| Who owns what, calendar | [docs/ROLES.md](docs/ROLES.md) |
| Every file's format | [docs/DATA_CONTRACTS.md](docs/DATA_CONTRACTS.md) |
| Why each choice was made | [docs/DECISIONS.md](docs/DECISIONS.md) |
| How references and verdicts are decided | [docs/VERDICT_GUIDE.md](docs/VERDICT_GUIDE.md) |
| Data sources, links, licences | [docs/DATASETS.md](docs/DATASETS.md) |
| Shared code | `src/foodkg/` ([README](src/foodkg/README.md)) |
| Scripts, in run order | `scripts/` ([README](scripts/README.md)) |
| Settings | `configs/` ([README](configs/README.md)) |
| Large files | the Google Drive folder `P12-data`, reached only through `foodkg.config.path` |
