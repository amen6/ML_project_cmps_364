# GitHub setup and roadmap (repository admin)

Repo: https://github.com/amen6/ML_project_cmps_364 (private, free plan, collaborators added)

---

## Part A: Setup (do once, about 1 hour)

> **Status (Nov 25):** steps 1–3 are done (commit `53e99f6`, the review of Nov 22, and the
> final validation of Nov 25 that switched the data plan). Steps 4–7 are still to check. This
> part is kept as a record and for re-creating the repo if ever needed.
>
> **After the Nov 25 update, re-run step 5** (`bash tools/setup_github.sh`): it moves the Gate 1
> milestone to Sat Nov 28, closes the open issues listed in `tools/tasks_obsolete.txt` (13 tasks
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

Go to **Settings → General → Pull Requests** and set:
- ✅ Allow squash merging. Untick merge commits and rebase merging, so `main` gets one clean commit per PR.
- ✅ Always suggest updating pull request branches
- ✅ Automatically delete head branches

Then check **Settings → Collaborators** and make sure all 3 invites show as accepted.

### 5. Labels, milestones and task issues (one command)

Install the GitHub CLI (https://cli.github.com), then run:

```bash
gh auth login                      # choose GitHub.com, HTTPS, login with browser
bash tools/setup_github.sh
```

This creates:
- labels `member-1` … `member-4`, `everyone`, `task`, `blocked`, `report`, `bug` and `decision`
- milestones Gate 1 (Sat Nov 28), Gate 2, Gate 3 and Submission (existing ones get these dates)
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
> 2. Read CONTRIBUTING.md (5 min). Main rule: never push to main; open a PR and your review partner approves.
> 3. Make a fine-grained token for Colab (steps in CONTRIBUTING.md) and save it as GH_TOKEN in Colab Secrets.
> 4. Assign yourself to your issues (filter by your member-X label).
> 5. When you open a PR, add your review partner under Reviewers (chain 1 → 2 → 3 → 4 → 1).

---

## Part B: Roadmap (what you do as admin, week by week)

### Every day (about 10 minutes)
- Review your partner's PRs within 24 hours.
- Look at **Pull requests**: anything open more than a day with green CI and no review? Ping the reviewer.
- Check that nobody pushed to `main` directly:
  ```bash
  git fetch && git log origin/main --oneline -15
  ```
  Squash-merged PRs end in `(#N)`. A line without it means someone pushed directly, so remind them of the rule.

### Gate 1: Sat Nov 28 (test set frozen, graph v0, skeleton runs end to end)
1. Merge everything that's approved and green.
2. In a fresh Colab, clone `main`, run `python scripts/00_check_env.py`, `pytest -q`, and the 10-dish skeleton.
3. Check the freeze list: `data/manual/split.json`, `data/test/questions.jsonl`, `consistency.jsonl`, `unanswerable.jsonl` exist and are reviewed; every row of `data/manual/arab_dish_nutrients.csv` has `checked_by` filled; `rules.csv` is filled and checked.
4. Tag it:
   ```bash
   git checkout main && git pull
   git tag -a gate1-data -m "Gate 1: test set and split frozen"
   git push origin gate1-data
   ```
5. From now on, `data/test/` and `split.json` are frozen. Any change needs the whole team's agreement and a note in the report.
6. Close the Gate 1 milestone, and move unfinished issues to Gate 2.

### Gate 2: Tue Dec 1 (full pipeline runs end to end)
1. Merge, run `11_run_systems.py` for all four systems from a fresh session.
2. Tag `gate2-pipeline` (same commands, new name).
3. Record the LLM decision (keep Qwen or move to a paid API) in `docs/DECISIONS.md` (open question O7).

### Gate 3: Tue Dec 8 (results frozen)
1. From a fresh Colab, regenerate every table (`12_make_tables.py`) and check that they match.
2. Tag `gate3-results`.
3. After this tag, only report and slides work. Any bug fix means rerunning everything it touches, so open an issue first.

### Week 4: report and submission
- The report and slides go in `report/` (or link the shared doc in the README).
- Sat Dec 12: merge the draft sections.
- Before submitting:
  - pin versions in `requirements.txt` (`pip freeze` from the final Colab)
  - delete stub scripts that were never used
  - add a short "Results" section and "How to reproduce" commands to the README
  - make sure no data, weights or secrets are in git: `git ls-files | grep -E "\.(pt|parquet|bin)$"` should print nothing
- Tag `v1.0`, then go to **Releases → Draft a new release**, choose `v1.0`, and publish. GitHub attaches a source zip you can submit.
- If the instructor needs access, add them as a collaborator with Read access, or ask whether a zip of v1.0 is enough.
