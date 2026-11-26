# GitHub setup (once) and gate checklists (each gate's captain)

Repo: https://github.com/amen6/ML_project_cmps_364 (private, free plan, collaborators added)

---

## Part A: Setup (do once, about 1 hour)

> **Status (Nov 25):** steps 1–3 are done (commit `53e99f6`, the review of Nov 22, and the
> final validation of Nov 25 that switched the data plan). Steps 4–7 are still to check. This
> part is kept as a record and for re-creating the repo if ever needed.
>
> **After the Nov 25 update, re-run step 5** (`bash tools/setup_github.sh`): it moves the Gate 1
> milestone to Sun Nov 29 (and Gate 2 to Thu Dec 3, Submission to Mon Dec 14), closes the open issues listed in `tools/tasks_obsolete.txt` (13 tasks
> about Recipe1M+, RecipeNLG, FAO and the random split) with a comment, and creates the 14 new
> tasks of the data plan. Nothing is duplicated.

### 1. Put the skeleton into your repo

On your computer, in a terminal (Git Bash on Windows):

```bash
git clone https://github.com/amen6/ML_project_cmps_364.git
cd ML_project_cmps_364
```

Unzip the skeleton and copy **everything** inside it into this folder, including the hidden `.github/` folder and `.gitignore`. If GitHub created a README when you made the repo, let the skeleton's README replace it.

Check that the hidden files came across:

```bash
ls -a            # you should see .github  .gitignore  src  scripts  tests ...
```

### 2. Test it locally (optional, about 2 minutes)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
ruff check src tests scripts demo
pytest -q                          # every test should pass
```

### 3. First push (the only direct push to main, ever)

```bash
git add -A
git commit -m "repo: project skeleton, CI, templates"
git push origin main
```

Then open the repo's **Actions** tab. The "CI" run should turn green within about a minute.

### 4. Repository settings

Go to **Settings → General → Pull Requests** and set (D23):
- ✅ Allow merge commits (workstream PRs) and ✅ Allow squash merging (`shared/` PRs); ❌ rebase merging.
- ✅ Always suggest updating pull request branches
- ❌ **Automatically delete head branches**: off, because the four workstream branches live
  for three weeks. Delete each `shared/` branch by hand after its merge.
- Optional, with GitHub Pro (free in the GitHub Student Developer Pack): a branch rule on
  `main` requiring a pull request, 1 approval and the CI checks.

Then check **Settings → Collaborators** and make sure all 3 invites show as accepted.

### 5. Labels, milestones and task issues (one command)

Install the GitHub CLI (https://cli.github.com), then run:

```bash
gh auth login                      # choose GitHub.com, HTTPS, login with browser
bash tools/setup_github.sh
```

This creates:
- labels `member-1` … `member-4`, `everyone`, `task`, `blocked`, `report`, `bug` and `decision`
- milestones Gate 1 (Sun Nov 29), Gate 2 (Thu Dec 3), Gate 3 (Tue Dec 8) and Submission (Mon Dec 14); existing ones get these dates
- about 70 task issues from the team plan, each labelled with its owner; open issues listed in
  `tools/tasks_obsolete.txt` are closed

Close the issues for tasks that are already done.

**Without the CLI:** create the labels in **Issues → Labels** and the milestones in **Issues → Milestones** by hand, and skip the bulk issues.

### 6. Project board

1. On your GitHub profile, go to **Projects → New project → Board**, and name it "P12".
2. In the project, go to **⋯ → Settings → Manage access**, and add the 3 teammates as Write.
3. In the repo, go to **Projects → Link a project**, and choose P12.
4. In the project, go to **⋯ → Workflows**:
   - turn on **Auto-add to project** (filter: `is:issue,pr is:open`)
   - check that **Item closed** and **Pull request merged** both move items to Done
5. Set the columns to **Todo → In progress → In review → Done**.
6. Optional: add a view grouped by milestone to see each gate's remaining tasks.

### 7. Message to the team

> Repo is ready: https://github.com/amen6/ML_project_cmps_364
> 1. Accept the collaborator invite (check your email).
> 2. Read your playbook in docs/members/ (all of it) and docs/GIT_WORKFLOW.md §1–§7.
> 3. Make a fine-grained token for Colab (GIT_WORKFLOW §1b) and save it as GH_TOKEN in Colab Secrets.
> 4. Assign yourself to your issues (filter by your member-N label).
> 5. Jad and Moussa: run `bash tools/hide_test_set.sh member1` / `member3` in every clone.
> 6. Your reviewer: Jouni reviews Jad, Moussa reviews Jouni, Amen reviews Moussa, Jad reviews Amen.

---

## Part B: Gate checklists and daily habits

Nobody's job is "the repository": every member keeps these habits, and each gate's captain
(docs/ROLES.md) runs that gate's checklist.

### Every day (everyone, about 5 minutes)
- Review the PRs of the member whose output you use, within 24 hours (docs/ROLES.md).
- `git merge origin/main` into your branch after every merge to `main`.
- Look at **Pull requests**: anything open more than a day with green CI and no review? Ping the reviewer.
- Check that nobody pushed to `main` directly:
  ```bash
  git fetch && git log origin/main --oneline -15
  ```
  Squash-merged PRs end in `(#N)`. A line without it means someone pushed directly, so remind them of the rule.

### Gate 1: Sun Nov 29 (captain: Member 4; data and test set frozen, graph v0, skeleton runs end to end)
1. Merge everything that's approved and green.
2. In a fresh Colab, clone `main`, run `python scripts/00_check_env.py`, `pytest -q`, and the skeleton
   (`11_run_systems.py --system graph_rag_untrained --test-set dev --graph v0`: 20 lines, scored).
3. Check the freeze list: `data/manual/split.json`, `data/test/questions.jsonl`, `consistency.jsonl`, `unanswerable.jsonl` exist and are reviewed; every row of `data/manual/arab_dish_nutrients.csv` has `checked_by` filled; `rules.csv` is filled and checked; `arab_recipes.csv` has no `?` left; the extraction output (`arab_extracted`) is frozen.
4. Tag it:
   ```bash
   git checkout main && git pull
   git tag -a gate1-data -m "Gate 1: test set and split frozen"
   git push origin gate1-data
   ```
5. From now on, `data/test/` and `split.json` are frozen. Any change needs the whole team's agreement and a note in the report.
6. Close the Gate 1 milestone, and move unfinished issues to Gate 2.

### Gate 2: Thu Dec 3 (captain: Member 1; full pipeline runs end to end)
1. Merge, run `11_run_systems.py` for all four systems from a fresh session (with M1 v1 and the stage-1 retriever).
2. Tag `gate2-pipeline` (same commands, new name).
3. Record the LLM decision (keep Qwen or move to a paid API) in `docs/DECISIONS.md` (open question O7).
4. The captain posts the gate result in the team chat with aggregate numbers only (Moussa
   sees no test question before Sun Dec 6).

### Gate 3: Tue Dec 8 (captain: Member 2; results frozen)
1. From a fresh Colab, regenerate every table (`12_make_tables.py`); `git status` must show no
   change in `results/tables/` (the tables reproduce exactly). Ratings are in.
2. Tag `gate3-results`.
3. After this tag, only report and slides work. Any bug fix means rerunning everything it touches, so open an issue first.

### Phase 4: report and submission
- The report and slides go in `report/` (or link the shared doc in the README).
- Thu Dec 10: drafts. Fri Dec 11: merge the draft sections. Sun Dec 13: rehearsal. Mon Dec 14: submit (captain: Member 3).
- Before submitting:
  - pin versions in `requirements.txt` (`pip freeze` from the final Colab)
  - delete stub scripts that were never used
  - add a short "Results" section and "How to reproduce" commands to the README
  - make sure no data, weights or secrets are in git: `git ls-files | grep -E "\.(pt|parquet|bin)$"` should print nothing
- Tag `v1.0`, then go to **Releases → Draft a new release**, choose `v1.0`, and publish. GitHub attaches a source zip you can submit.
- If the instructor needs access, add them as a collaborator with Read access, or ask whether a zip of v1.0 is enough.
