# Git workflow: every command you need

This page is the complete git manual for the four of us (and for our AI agents). Follow it
literally. The short version of the rules is in [CONTRIBUTING.md](../CONTRIBUTING.md); who
reviews whom is in [ROLES.md](ROLES.md).

Contents: [The picture](#the-picture) · [1. One-time setup](#1-one-time-setup) ·
[2. Every Colab session](#2-every-colab-session) · [3. Your daily loop](#3-your-daily-loop) ·
[4. What to commit](#4-what-to-commit-and-what-never) ·
[5. Opening a pull request](#5-opening-a-pull-request) · [6. Reviewing](#6-reviewing-a-pull-request) ·
[7. Merging](#7-merging) · [8. Shared files](#8-shared-files-shared-branches) ·
[9. Staying in sync](#9-staying-in-sync) · [10. Conflicts](#10-merge-conflicts) ·
[11. Tags](#11-tags-gate-captains-only) · [12. Fixing mistakes](#12-fixing-mistakes) ·
[13. Windows notes](#13-windows-notes)

---

## The picture

```
main ──●────────────●───────────────●──────────●─────────●──── (only pull requests land here)
        \          / \             / \        /         /
data-kg  ●──●──●──●   ●──●──●──●──●   ●──●──●   ...    /      Jad     (Member 1)
m1-gnn   ●──●──●──●──●──●──────●──●──●──●──────●──●──●       Jouni   (Member 2)
m2-retriever, qa-eval: the same                              Moussa (3), Amen (4)
shared/<topic>: short branch from main → small PR → squash → deleted the same day
```

- **`main`** only changes through pull requests (PRs). Nobody pushes to it. GitHub cannot
  block pushes on our free private repo, so this is a team rule.
- **One long-lived branch per workstream**, kept for the whole project:

| Branch | Owner | PRs reviewed by |
|---|---|---|
| `data-kg` | Jad (Member 1) | Jouni |
| `m1-gnn` | Jouni (Member 2) | Moussa |
| `m2-retriever` | Moussa (Member 3) | Amen |
| `qa-eval` | Amen (Member 4) | Jad (the test-set PR: Jouni, see [§6](#6-reviewing-a-pull-request)) |

- **`shared/<topic>`** branches are for the shared files ([§8](#8-shared-files-shared-branches)).
- **Tags** mark the gates: `gate1-data`, `gate2-pipeline`, `gate3-results`, `v1.0`.

Work flows between us in two ways only: **code through `main`** (merged PRs) and **data
through the Drive folder `P12-data`**. Never merge another person's branch into yours.

---

## 1. One-time setup

### a. On your laptop

1. Install **Git** (https://git-scm.com; on Windows this gives you *Git Bash*, use it for every
   command on this page), **Python 3.10, 3.11 or 3.12**, the **GitHub CLI**
   (https://cli.github.com; **required**: it is how Claude Code sees our issues and pull
   requests), and optionally VS Code. Then log in once: `gh auth login` → GitHub.com →
   HTTPS → *Login with a web browser*. Check: `gh issue list --label member-1` lists issues.
2. Tell git who you are (use the email of your GitHub account, so your commits link to you):

```bash
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
git config --global pull.rebase false        # "git pull" merges; never rebases
git config --global core.autocrlf false      # our .gitattributes handles line endings
git config --global core.longpaths true      # Windows only, harmless elsewhere
```

3. Accept the collaborator invite from `amen6` (email or https://github.com/notifications).
4. Clone and install:

```bash
git clone https://github.com/amen6/ML_project_cmps_364.git
cd ML_project_cmps_364
python -m venv .venv
source .venv/Scripts/activate                # Git Bash on Windows
# source .venv/bin/activate                  # macOS / Linux
pip install -e ".[dev]"
pytest -q                                    # everything passes
```

The first `git clone` or `git push` opens a browser window to log in to GitHub (Windows
Credential Manager). On macOS/Linux run `gh auth login` once (GitHub.com → HTTPS → browser).

5. Create **your** branch (once, the first day). If it already exists on GitHub, the second
   line just switches to it:

```bash
git checkout main && git pull
git checkout -b data-kg 2>/dev/null || git checkout data-kg      # your branch name
git push -u origin data-kg
```

6. **Jad and Moussa only:** hide the test-question files in this clone
   ([LEAKAGE.md](LEAKAGE.md) rule 20). Jad until his 40 blind answers are handed in
   (Mon Nov 30), Moussa until the final M2 checkpoints (Sun Dec 6):

```bash
bash tools/hide_test_set.sh member1      # Jad
bash tools/hide_test_set.sh member3      # Moussa
bash tools/hide_test_set.sh status       # check
```

### b. A GitHub token for Colab (once)

GitHub → **Settings → Developer settings → Personal access tokens → Fine-grained tokens →
Generate new token**: name `p12-colab`, expiration **Dec 31, 2026**, resource owner `amen6`
(if it is not offered, choose yourself; collaborators can still be given access), repository
access **Only select repositories → `amen6/ML_project_cmps_364`**, permissions **Contents:
Read and write**, **Pull requests: Read and write**. Copy it once.

In Colab: the **key icon** (Secrets) in the left bar → **Add new secret** → name `GH_TOKEN`,
value = the token → turn on **Notebook access**. Never paste the token into a cell, a file or
the chat. If a token leaks, delete it on GitHub immediately and make a new one.

---

## 2. Every Colab session

Colab forgets everything when the session ends: clone fresh each time, push before you close.

```python
# Cell 1: Drive + your branch (about 1 minute)
from google.colab import drive, userdata
drive.mount('/content/drive')
BRANCH = "m1-gnn"                       # data-kg / m1-gnn / m2-retriever / qa-eval
token = userdata.get('GH_TOKEN')
!git clone -q -b {BRANCH} https://{token}@github.com/amen6/ML_project_cmps_364.git /content/repo
%cd /content/repo
!git config user.name "Your Name" && git config user.email "you@example.com"
!git merge -q origin/main -m "merge main"   # take everyone's merged work
# Jad / Moussa only (see §1a.6):  !bash tools/hide_test_set.sh member3
```

```python
# Cell 2: install, then make `import foodkg` work in this notebook
!pip install -q -e ".[gnn,llm,dev]"     # your extras: docs/COLAB.md §2
import sys; sys.path.insert(0, "/content/repo/src")
!python scripts/00_check_env.py
```

To save code you changed in Colab:

```python
!git status
!git add src/foodkg/m1/model.py tests/test_m1_model.py
!git commit -m "m1: R-GCN encoder and level head"
!git push
```

Notebooks: **Edit → Clear all outputs** before committing one (outputs can hold tokens and
megabytes of logs). Logic never lives in a notebook ([notebooks/README.md](../notebooks/README.md)).
A good split: write code on your laptop (with your agent), push, then pull it in Colab to run
the GPU parts.

---

## 3. Your daily loop

**Start of the day** (laptop or Colab):

```bash
git checkout data-kg                     # your branch
git fetch origin
git merge origin/main                    # everyone's merged work (daily, and after every merge)
pytest -q                                # still green?
```

**While you work**, commit small steps (each one passes the checks):

```bash
ruff check src tests scripts demo && pytest -q
git status                               # read it: only your files? no data files?
git add src/foodkg/graph/io.py tests/test_io.py
git commit -m "graph: load_graph() on the toy graph"
git push
```

**End of the day:** push everything, then post your 3-line update in the team chat
([COORDINATION.md](COORDINATION.md#3-daily-update-by-10-pm)).

Commit message: `<area>: <what changed>`, lowercase area = the folder or topic:
`data:`, `extraction:`, `graph:`, `m1:`, `m2:`, `qa:`, `systems:`, `eval:`, `docs:`,
`tests:`, `configs:`, `demo:`. Examples: `m1: DistMult link head`, `eval: bootstrap CIs`.

---

## 4. What to commit and what never

| Commit | Never commit (it goes to Drive `P12-data`, or nowhere) |
|---|---|
| code in `src/`, `scripts/`, `tests/`, `demo/` | downloads (`raw/`), processed data, the graph CSVs |
| small hand-made CSVs in `data/manual/`, `data/test/`, `data/dev/` | model weights, embeddings (`.pt`), `.parquet`, `.zip` |
| result files in `results/` (small JSON/JSONL/CSV/MD, PNG figures) | book photos, book text, OCR text, `arab_recipes.csv` |
| docs and READMEs | tokens, API keys, `.env`, Colab outputs |

- Always `git status` before `git add`, and add files **by name**.
- Staged something by mistake: `git restore --staged <file>`.
- `.gitignore` already blocks most data types, and CI rejects any file over 2 MB.

---

## 5. Opening a pull request

**When:** a hand-off in your playbook is ready, and at least at every sync point and gate
([ROLES.md](ROLES.md#calendar-submission-mon-dec-14)). Smaller is better: one hand-off per PR.

**On the website:**
1. Push your branch. GitHub shows **Compare & pull request** (or go to **Pull requests →
   New pull request**). **base: `main`**, **compare: your branch**.
2. Title: `<area>: <what>` (e.g. `graph: graph v0 builder and load_graph`).
3. Fill in the template (it opens by itself): what changes, `Closes #<issue>`, the checks,
   the leakage box, the command to reproduce, the output files on Drive.
4. Right side: **Reviewers** → your reviewer ([table above](#the-picture)), **Assignees** → you,
   **Labels** → your `member-N`, **Milestone** → the next gate.
5. **Create pull request**, then post the link in the team chat with one line.

**With the GitHub CLI:**

```bash
gh pr create --base main --head data-kg --title "graph: graph v0" --fill
gh pr edit --add-reviewer <their-github-username> --add-label member-1 --milestone "Gate 1"
gh pr view --web                        # finish the description in the browser
```

**After you open it:** CI runs (about a minute). A red X: click *Details*, fix, commit, push to
the same branch (the PR updates itself). Answer every review comment with a commit or a reply.

---

## 6. Reviewing a pull request

You review the PRs of the member **whose output you use**, within **24 hours**:
Jouni reviews Jad, Moussa reviews Jouni, Amen reviews Moussa, Jad reviews Amen. Shared-file
PRs need two approvals (anyone).

**Exception, the test-set PR** (Amen, Sun Nov 29, files in `data/test/`): reviewed by **Jouni**.
Jad and Moussa never open it (rule 20). Before gate 1, Amen's other PRs must not contain any
test question (his tests use invented questions about training dishes).

Checklist (5–15 minutes):
1. **CI is green.**
2. **Files** (tab *Files changed*): only the author's files ([ownership](ROLES.md#file-ownership)),
   or a shared file on a `shared/` branch. No data, weights, tokens.
3. **Contracts:** an output the PR produces matches [DATA_CONTRACTS.md](DATA_CONTRACTS.md)
   (columns, ids, units). A changed format updates that page in the same PR.
4. **Leakage:** the box is ticked honestly; look for any use of test dishes or test questions
   in training, tuning, prompts or templates.
5. **Tests:** something you depend on has a test; read it.
6. **Try it** when you are the next user: `gh pr checkout <number>` (or
   `git fetch origin pull/<number>/head:pr-<number> && git checkout pr-<number>`), run the
   tests or the script on the toy graph, then `git checkout <your branch>`.
7. **Review changes → Approve**, or **Request changes** with concrete comments
   ("`edges.csv` has `split` empty for Arab dishes; DATA_CONTRACTS §5 says train/test").

Small issues (a typo, a docstring) → approve with a comment; don't block a hand-off for them.

---

## 7. Merging

The **author** merges after one approval (two for `shared/`) and green CI:

| Branch type | Button | Then |
|---|---|---|
| your workstream branch | **Create a merge commit** (not squash) | keep the branch, keep working on it |
| `shared/<topic>` | **Squash and merge** | **Delete branch** |

Never *Rebase and merge*. Why merge commits for workstream branches: your branch lives for
three weeks; with merge commits, `main` already contains your old commits, so your next PR
shows only new work and never conflicts with your own earlier changes.

**Right after a merge,** post in the chat: *"merged #12 graph v0 builder: please merge main
today"*. Everyone (you included) runs `git fetch origin && git merge origin/main` the same day.

---

## 8. Shared files (`shared/` branches)

Shared files: `src/foodkg/schema.py`, `levels.py`, `verdict.py`, `config.py`, `llm.py`,
`configs/paths.yaml`, `docs/DATA_CONTRACTS.md`, `docs/LEAKAGE.md`, `pyproject.toml`.
They never change on a workstream branch (four branches editing them would conflict, and
everyone depends on them):

```bash
git fetch origin
git checkout -b shared/add-dev-questions-path origin/main
# make the small change, with its test; update DATA_CONTRACTS.md if a format changes
ruff check src tests scripts demo && pytest -q
git add configs/paths.yaml docs/DATA_CONTRACTS.md
git commit -m "configs: dev_questions path"
git push -u origin shared/add-dev-questions-path
# open the PR: two approvals, Squash and merge, Delete branch, tell the team
git checkout <your branch> && git fetch origin && git merge origin/main
```

`llm.py` is Amen's file, but everyone imports it: Amen changes it through `shared/` PRs too
(after Thu Nov 26 only bug fixes; `configs/llm.yaml` is frozen).

---

## 9. Staying in sync

- **Merge `main` into your branch every morning and after every merge to `main`**
  (`git fetch origin && git merge origin/main`). Small, frequent merges never hurt; one big
  merge at the end always does.
- **Need someone's code before it is merged?** Ask them to open a small PR now. Never
  `git merge origin/<their branch>` into yours: your next PR would carry their unreviewed work.
- **Need someone's data?** Data is on Drive; read it through `foodkg.config.path`. A file
  that isn't there yet: use the stand-in from [COORDINATION.md](COORDINATION.md#4-every-hand-off-and-what-to-do-if-it-is-late).

---

## 10. Merge conflicts

A conflict means you and `main` changed the same lines. Git stops the merge and marks them:

```
<<<<<<< HEAD
your version
=======
the version on main
>>>>>>> origin/main
```

1. `git status` lists the files ("both modified").
2. Open each file, keep what is right (usually **both** changes), delete the three marker lines.
3. `ruff check src tests scripts demo && pytest -q`.
4. `git add <file>` for each, then `git commit` (the merge message is ready; save and close).
5. `git push`.

Lost? `git merge --abort` puts everything back as before the merge; ask the owner of the
file (it is in the ownership table) and try again together.

**The one conflict we expect:** `data/manual/arab_dish_nutrients.csv`. Moussa fills
`checked_by` on the 30 LU rows (lines 2–31) and Jad on the 91 book rows (lines 32–122); the
two blocks touch at lines 31/32. Moussa's PR merges first (Thu by 6 pm), Jad merges `main`
before he starts. If git still reports a conflict there, keep Moussa's line 31 and Jad's
line 32.

---

## 11. Tags (gate captains only)

| Tag | When | Captain |
|---|---|---|
| `gate1-data` | Sun Nov 29, 8 pm: test sets, split and extraction frozen | Amen |
| `gate2-pipeline` | Thu Dec 3, 8 pm: full pipeline runs | Jad |
| `gate3-results` | Tue Dec 8, 8 pm: every table reproduced from a clean session | Jouni |
| `v1.0` | Mon Dec 14: submission | Moussa |

After the gate checklist in [GITHUB_SETUP.md](GITHUB_SETUP.md#part-b-gate-checklists-and-daily-habits):

```bash
git fetch origin && git checkout main && git pull
git tag -a gate1-data -m "Gate 1: test sets, split and extraction frozen"
git push origin gate1-data
```

Wrong commit tagged and nobody has used it yet: `git tag -d gate1-data && git push --delete
origin gate1-data`, then tag again. After that, tags never move.

---

## 12. Fixing mistakes

| Situation | Do this |
|---|---|
| Edited files but want them back as committed | `git restore <file>` (all: `git restore .`) |
| Changes on the wrong branch, not committed | `git stash` → `git checkout <right branch>` → `git stash pop` |
| Last commit was wrong, **not pushed** | `git reset --soft HEAD~1` (changes kept, commit undone) |
| Last commit was wrong, **already pushed** | fix it with a new commit (never rewrite pushed history) |
| Committed on `main` by mistake, not pushed | see below |
| Pushed to `main` by mistake | don't fix it alone: tell the team; Amen reverts it with a PR (`git revert <sha>`) |
| Committed a data file, not pushed | `git reset --soft HEAD~1`, `git restore --staged <file>`, commit again |
| Pushed a token or key | **revoke it on GitHub/the provider now**, make a new one, tell the team |
| Pushed a data file or book photo | delete it in a new commit (`git rm --cached <file>`), tell Amen (CI will flag it) |
| `push` rejected ("fetch first") | `git pull` (merges), fix any conflict, `git push` |
| "detached HEAD" | `git checkout <your branch>` |
| A merge went wrong half way | `git merge --abort` |
| Lost a commit | `git reflog` → find it → `git branch rescue <sha>` |
| `git` says a `.lock` file exists | another git command is running; if none is, delete that `.lock` file |

**Committed on `main` by mistake (not pushed):**

```bash
git log --oneline origin/main..main      # these are the commits made on main
git branch rescue                        # keep them safe
git reset --hard origin/main             # main is clean again
git checkout data-kg                     # your branch
git cherry-pick origin/main..rescue      # copy them onto your branch
git branch -D rescue
```

---

## 13. Windows notes

- Use **Git Bash** for every command here (`bash tools/...` scripts need it).
- The venv: `source .venv/Scripts/activate` in Git Bash, `.venv\Scripts\activate` in cmd.
- Files are stored with LF line endings (`.gitattributes`). If an old clone shows every file
  as modified but `git diff --ignore-cr-at-eol` shows nothing: commit your real work, then
  `git rm -r --cached -q . && git reset --hard`.
- Point the code at your local Drive copy once: `setx FOODKG_DATA_ROOT "G:\My Drive\P12-data"`
  (new terminal after), see [COLAB.md §5](COLAB.md#5-on-your-laptop-no-gpu-needed-for-data-work-tests-and-tables).
