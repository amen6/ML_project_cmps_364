# tools/: repository admin helpers (Member 4)

| File | What |
|---|---|
| `setup_github.sh` | creates the labels, the milestones (Gate 1 on Sat Nov 28, Gate 2, Gate 3, Submission; existing milestones are moved to these dates), closes open issues listed in `tasks_obsolete.txt`, and creates one issue per task in `tasks.tsv`, using the GitHub CLI. Safe to re-run: labels and issues (by title) that already exist are skipped |
| `tasks.tsv` | every task from the team work plan: `title<TAB>member label<TAB>milestone` (updated for the data plan of Nov 25) |
| `tasks_obsolete.txt` | titles of tasks the data plan dropped (Recipe1M+, RecipeNLG, FAO, random split): the script closes them with a comment |

```bash
gh auth login                    # once
bash tools/setup_github.sh       # from the repository root (Git Bash on Windows)
```

To add a task: add a line to `tasks.tsv` (tabs, not spaces) and re-run the script; only the
new issue is created. To retire one: move its exact title to `tasks_obsolete.txt`.
Details: [docs/GITHUB_SETUP.md](../docs/GITHUB_SETUP.md).
