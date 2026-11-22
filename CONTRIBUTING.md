# How we work

## The rules

1. **Never push to `main`.** Every change goes through a pull request (PR). On our free plan GitHub can't block direct pushes, so this is a team rule.
2. **Only edit files you own** (see the ownership list in the README). If you find a bug in someone else's file, open an issue using the "Bug" template and include the command that reproduces it.
3. **Before every PR:** run `ruff check src tests scripts && pytest -q`. CI runs the same checks, and a red X means don't merge.
4. **Reviews:** review chain 1 → 2 → 3 → 4 → 1. Member 1 reviews Member 2, 2 reviews 3, 3 reviews 4, 4 reviews 1. When you open a PR, pick your partner under **Reviewers** on the right. Review within 24 hours.
5. **Merge** only when CI is green and your partner has approved. The PR author merges, using "Squash and merge".
6. **Small PRs, at least one a day.** Link the issue in the description ("Closes #12") so the board updates itself.
7. **No data, weights, tokens or API keys in git.** Large files go in the Drive folder `P12-data`.
8. Post a 3-line update (done / next / blocked) in the team chat by 10 PM daily.

## Your daily loop

```bash
git checkout main
git pull                                   # get everyone's merged work
git checkout -b m2/entity-linking          # branch name: <area>/<short-topic>
# ... edit your files ...
ruff check src tests scripts && pytest -q
git add -A
git commit -m "m2: add Arabic normalization to link.py"
git push -u origin m2/entity-linking       # then open the PR link it prints
```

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

## Working from Colab

1. **Make a token (once):** GitHub → Settings → Developer settings → Personal access tokens → Fine-grained tokens → Generate.
   - Repository access: only `amen6/ML_project_cmps_364`.
   - Permissions: Contents = Read and write, Pull requests = Read and write.
2. **Save it in Colab:** click the key icon (Secrets) in the left bar, add `GH_TOKEN`, and turn on notebook access.
3. **Clone and set up:**

```python
from google.colab import drive, userdata
drive.mount('/content/drive')
token = userdata.get('GH_TOKEN')
!git clone https://{token}@github.com/amen6/ML_project_cmps_364.git
%cd ML_project_cmps_364
!git config user.name "Your Name"
!git config user.email "your-github-email@example.com"
!pip install -q -e ".[gnn,llm,dev]"
```

Then use the same branch and commit commands as above, with `!` in front. Colab deletes its files when the session ends, so **push before you close it**. Training checkpoints go to Drive, not git.

## Commit messages

`<area>: <what changed>`, for example `m1: add DistMult link head`, `eval: bootstrap CIs`, `data: 20 more Arab dishes`.

## Gate days (Tuesdays)

Member 4 merges everything that's ready, runs the full pipeline from a clean session, and tags the result. Don't merge big changes in the hour before the gate call.
