# tools/: repository admin helpers (Member 4)

| File | What |
|---|---|
| `setup_github.sh` | creates the labels, milestones (Gate 1, 2, 3, Submission) and one issue per task in `tasks.tsv`, using the GitHub CLI. Safe to re-run: it skips labels, milestones and issues (by title) that already exist |
| `tasks.tsv` | every task from the team work plan: `title<TAB>member label<TAB>milestone` |

```bash
gh auth login                    # once
bash tools/setup_github.sh       # from the repository root (Git Bash on Windows)
```

To add a task: add a line to `tasks.tsv` (tabs, not spaces) and re-run the script; only the
new issue is created. Details: [docs/GITHUB_SETUP.md](../docs/GITHUB_SETUP.md).
