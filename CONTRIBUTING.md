# How we work

Four people, four weeks, one repository. These rules keep us from breaking each other's work.

## The rules

1. **Never push to `main`.** Every change goes through a pull request (PR). On our free plan
   GitHub can't block direct pushes to a private repo, so this is a team rule.
2. **Only edit files you own** (table in [docs/ROLES.md](docs/ROLES.md#file-ownership)). Found a
   bug in someone else's file? Open an issue with the **Bug** template and include the
   command that reproduces it. Shared files (`schema.py`, `levels.py`, `verdict.py`,
   `config.py`, `configs/paths.yaml`, `docs/`) change only through a PR everyone can see.
3. **Before every PR:** `ruff check src tests scripts demo && pytest -q`. CI runs the same
   checks plus a large-file guard; a red X means don't merge.
4. **Reviews:** chain 1 → 2 → 3 → 4 → 1 (Member 1 reviews Member 2, 2 reviews 3, 3 reviews 4,
   4 reviews 1). Pick your partner under **Reviewers** when you open a PR. Review within 24 hours.
5. **Merge** only when CI is green and your partner has approved. The PR author merges with
   **Squash and merge**.
6. **Small PRs, at least one a day.** Link the issue in the description ("Closes #12") so the
   board updates itself.
7. **No data, weights, book photos, tokens or API keys in git.** Large files go in the Drive
   folder `P12-data`, at the path `configs/paths.yaml` gives them.
8. **No hard-coded paths.** Use `foodkg.config.path("name")`. New file? Add its name to
   `configs/paths.yaml` and its format to `docs/DATA_CONTRACTS.md` in the same PR.
9. **Keep the README of your folder true.** If you add a module or change what a folder
   holds, update that folder's `README.md` in the same PR.
10. **Leakage:** read [docs/LEAKAGE.md](docs/LEAKAGE.md) before you train or evaluate anything.
11. Post a 3-line update (done / next / blocked) in the team chat by 10 PM daily.

## Your daily loop

```bash
git checkout main
git pull                                   # get everyone's merged work
git checkout -b m2/entity-linking          # branch name: <area>/<short-topic>
# ... edit your files ...
ruff check src tests scripts demo && pytest -q
git status                                 # look before you add: no data files!
git add src/foodkg/qa/link.py tests/test_link.py
git commit -m "qa: Arabic normalization and alias matching in link.py"
git push -u origin m2/entity-linking       # then open the PR link it prints
```

Branch areas: `data`, `extraction`, `graph`, `m1`, `m2`, `qa`, `llm`, `systems`, `eval`,
`demo`, `docs`, `repo`, `report`.

If `main` moved while you were working:

```bash
git checkout main && git pull
git checkout m2/entity-linking
git merge main                             # fix conflicts if any, then push again
git push
```

After your PR is merged:

```bash
git checkout main && git pull
git branch -d m2/entity-linking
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

## Gate days (Sat Nov 28, Tue Dec 1, Tue Dec 8)

Member 4 merges everything that's ready, runs the full pipeline from a clean session, and
tags the result (`gate1-data`, `gate2-pipeline`, `gate3-results`). Don't merge big changes in
the hour before the gate call. Checklist: [docs/GITHUB_SETUP.md](docs/GITHUB_SETUP.md#part-b-roadmap-what-you-do-as-admin-week-by-week).

## Frozen things

| What | Frozen at | To change it |
|---|---|---|
| `data/manual/split.json`, `data/test/*` | tag `gate1-data` (Sat Nov 28) | whole team agrees + a note in the report |
| `configs/llm.yaml` | day 0 | only the gate-2 switch to a paid API, for all systems |
| `schema.edge_id()` | gate 1 | never (gold edge ids depend on it) |
| LLM extraction output | end of week 1 | never by hand (M1 is evaluated on catching its errors) |
| all results | tag `gate3-results` (Dec 8) | a bug fix means rerunning everything it touches; open an issue first |
