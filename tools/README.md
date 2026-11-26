# tools/: helper scripts

| File | What |
|---|---|
| `setup_github.sh` | creates the labels, the milestones (Gate 1 Sun Nov 29, Gate 2 Thu Dec 3, Gate 3 Tue Dec 8, Submission Mon Dec 14; existing milestones are moved to these dates), closes open issues listed in `tasks_obsolete.txt`, and creates one issue per task in `tasks.tsv`, using the GitHub CLI. Safe to re-run: existing labels and milestones are updated, existing issues (by title) are not duplicated but are moved to their owner and milestone in `tasks.tsv` |
| `tasks.tsv` | every task from the team work plan: `title<TAB>member label<TAB>milestone` (updated for the data plan of Nov 25) |
| `tasks_obsolete.txt` | titles of tasks that were dropped or renamed (data plan and team split of Nov 25): the script closes them with a comment |
| `hide_test_set.sh` | hides the test-question files (and, for Moussa, the run files) in one clone with git's sparse checkout: `member1` (Jad, until his blind answers), `member3` (Moussa, until Sun Dec 6), `status`, `off`. LEAKAGE rule 20 |

```bash
gh auth login                    # once (Amen, the repository admin)
bash tools/setup_github.sh       # from the repository root (Git Bash on Windows)
bash tools/hide_test_set.sh status   # anyone: is the test set hidden in this clone?
```

To add a task: add a line to `tasks.tsv` (tabs, not spaces) and re-run the script; only the
new issue is created. To retire one: move its exact title to `tasks_obsolete.txt`.
Details: [docs/GITHUB_SETUP.md](../docs/GITHUB_SETUP.md).
