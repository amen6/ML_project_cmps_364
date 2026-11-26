# How we work

Four people, four workstreams, one repository. These rules keep us from breaking each
other's work. Who owns what: [docs/ROLES.md](docs/ROLES.md). Your own plan:
[docs/members/](docs/members/README.md). Every git command, step by step:
[docs/GIT_WORKFLOW.md](docs/GIT_WORKFLOW.md). Hand-offs and fallbacks:
[docs/COORDINATION.md](docs/COORDINATION.md). AI agents: [AGENTS.md](AGENTS.md).

## The rules

1. **Never push to `main`.** Every change goes through a pull request (PR). On our free plan
   GitHub can't block direct pushes to a private repo, so this is a team rule.
2. **Only edit files you own** (table in [docs/ROLES.md](docs/ROLES.md#file-ownership)). Found a
   bug in someone else's file? Open an issue with the **Bug** template and include the
   command that reproduces it. Shared files (`schema.py`, `levels.py`, `verdict.py`,
   `config.py`, `llm.py`, `configs/paths.yaml`, `docs/DATA_CONTRACTS.md`, `docs/LEAKAGE.md`,
   `pyproject.toml`) change only through a `shared/` PR with two approvals.
3. **Before every PR:** `ruff check src tests scripts demo && pytest -q`. CI runs the same
   checks plus a large-file guard; a red X means don't merge.
4. **Reviews follow the data:** the member who uses your output reviews your PR, within 24
   hours: Jouni reviews Jad, Moussa reviews Jouni, Amen reviews Moussa, Jad reviews Amen.
   Exceptions: the test-set PR → Jouni only; Moussa's LU-check PR → Jad. Shared-file PRs
   need two approvals.
5. **Merge** only when CI is green and the reviewer has approved. The PR author merges:
   **Create a merge commit** for a workstream branch (keep the branch), **Squash and merge**
   for a `shared/` branch (then delete it). Never rebase-merge.
6. **Merge often.** PR from your workstream branch whenever a hand-off is ready, and at least
   at every sync point and gate. Link the issue ("Closes #12") so the board updates itself.
7. **No data, weights, book photos, tokens or API keys in git.** Large files go in the Drive
   folder `P12-data`, at the path `configs/paths.yaml` gives them.
8. **No hard-coded paths.** Use `foodkg.config.path("name")`. New file? Add its name to
   `configs/paths.yaml` and its format to `docs/DATA_CONTRACTS.md` in the same PR.
9. **Keep the README of your folder true.** If you add a module or change what a folder
   holds, update that folder's `README.md` in the same PR.
10. **Leakage:** read [docs/LEAKAGE.md](docs/LEAKAGE.md) before you train or evaluate anything.
11. Post a 3-line update (done / next / blocked) in the team chat by 10 PM daily.
12. **No test question, reference or single test answer** in the team chat, issues, PRs,
    commits, calls or the Claude project before Sun Dec 6 (LEAKAGE rule 20). Jad and Moussa
    hide the test files in their clones with `bash tools/hide_test_set.sh`.

## Your branch and your daily loop

Each workstream has **one long-lived branch**: `data-kg` (Jad), `m1-gnn` (Jouni),
`m2-retriever` (Moussa), `qa-eval` (Amen). Create it once (full guide:
[docs/GIT_WORKFLOW.md](docs/GIT_WORKFLOW.md)):

```bash
git checkout main && git pull
git checkout -b m2-retriever               # your workstream's branch
git push -u origin m2-retriever
```

Every day:

```bash
git checkout m2-retriever
git fetch origin && git merge origin/main  # take everyone's merged work first (daily!)
# ... edit your files ...
ruff check src tests scripts demo && pytest -q
git status                                 # look before you add: no data files!
git add src/foodkg/qa/link.py tests/test_link.py
git commit -m "qa: Arabic normalization and alias matching in link.py"
git push                                   # open a PR to main when a hand-off is ready
```

**When a PR from your branch is merged**, bring `main` back into your branch the same day
(`git fetch origin && git merge origin/main`) and keep working on the same branch.

**Shared files** (`schema.py`, `levels.py`, `verdict.py`, `config.py`, `llm.py`,
`configs/paths.yaml`, `docs/DATA_CONTRACTS.md`, `docs/LEAKAGE.md`) never change on a
workstream branch. Use a short-lived branch from `main`:

```bash
git checkout main && git pull
git checkout -b shared/add-calc-values-path
# ... the small change ...
git push -u origin shared/add-calc-values-path   # PR, two approvals, merge, tell the team
```

## Writing code here

- **Put logic in `src/foodkg/`, not in scripts or notebooks.** A script reads arguments,
  calls package functions, and writes files. A notebook only runs scripts (see
  [notebooks/README.md](notebooks/README.md)). That way everything is testable and reusable.
- **Import shared names, never retype them:** ids and relations from `foodkg.schema`, levels
  from `foodkg.levels`, verdicts from `foodkg.verdict`, the LLM from `foodkg.llm`.
- **Settings live in `configs/*.yaml`.** Don't bury a learning rate in code. Values the plan
  does not give are marked `[ours]`; log changes in [docs/DECISIONS.md](docs/DECISIONS.md).
- **Every script takes `--seed`** and sets every random seed (`random`, `numpy`, `torch`).
- **Brief docstrings and comments**: what the function does, its inputs and outputs.
- **Add a test** for anything another member depends on (formats, ids, verdicts, splits).
  Tests must run without a GPU, without Drive and without torch (CI has none of them):
  put torch-only tests behind `pytest.importorskip("torch")`.
- **Line length 100**, lint with ruff. Python 3.10+.

## Working from Colab

1. **Make a token (once):** GitHub → Settings → Developer settings → Personal access tokens →
   Fine-grained tokens → Generate.
   - Repository access: only `amen6/ML_project_cmps_364`.
   - Permissions: Contents = Read and write, Pull requests = Read and write.
2. **Save it in Colab:** click the key icon (Secrets) in the left bar, add `GH_TOKEN`, and turn
   on notebook access. Never paste the token in a cell or print it.
3. **Clone, install and check:** follow [docs/COLAB.md](docs/COLAB.md#2-start-of-every-colab-session).

Then use the same branch and commit commands as above, with `!` in front. Colab deletes its
files when the session ends, so **push before you close it**. Training checkpoints go to
Drive (through `foodkg.config.path`), not git.

## Commit messages

`<area>: <what changed>`, for example `m1: add DistMult link head`, `eval: bootstrap CIs`,
`data: 20 more Arab dishes`.

## Sync points and gates

Merge your branch to `main` at every one of them (8 pm unless the team agrees otherwise):

| When | What |
|---|---|
| Thu Nov 26 | sync: `foodkg.llm`, `usda_foods` |
| **Sun Nov 29** | **Gate 1** (captain: Amen): data and test sets frozen, tag `gate1-data` |
| Tue Dec 1 | sync: first M1 embeddings and level predictions (repaired graph v1: Wed) |
| **Thu Dec 3** | **Gate 2** (captain: Jad): full pipeline, tag `gate2-pipeline` |
| Fri Dec 4 | sync: final M1 outputs (seed 0) |
| Sun Dec 6 | sync: final M2 checkpoints; all M1 metrics |
| **Tue Dec 8** | **Gate 3** (captain: Jouni): results frozen, tag `gate3-results` |
| **Mon Dec 14** | **submission** (captain: Moussa): tag `v1.0` |

The gate captain merges what's ready, runs the pipeline from a clean session and tags the
result. Don't merge big changes in the hour before the gate call. Checklist: [docs/GITHUB_SETUP.md](docs/GITHUB_SETUP.md#part-b-gate-checklists-and-daily-habits).

## Frozen things

| What | Frozen at | To change it |
|---|---|---|
| `data/manual/split.json`, `data/test/*` | tag `gate1-data` (Sun Nov 29) | whole team agrees + a note in the report |
| `configs/llm.yaml` | Thu Nov 26 | only the gate-2 switch to a paid API, for all systems |
| `schema.edge_id()` | gate 1 | never (gold edge ids depend on it) |
| LLM extraction output | gate 1 | never by hand (M1 is evaluated on catching its errors) |
| all results | tag `gate3-results` (Dec 8) | a bug fix means rerunning everything it touches; open an issue first |
