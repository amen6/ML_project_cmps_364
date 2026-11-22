#!/usr/bin/env bash
# One-time setup of labels, milestones and task issues with the GitHub CLI.
# Run from the repo root after `gh auth login`:   bash tools/setup_github.sh
# Safe to re-run: existing labels/milestones are skipped. Issues are only created once
# (it stops if any issue labelled "task" already exists).
set -euo pipefail

REPO="${REPO:-amen6/ML_project_cmps_364}"

label() { gh label create "$1" --repo "$REPO" --color "$2" --description "$3" 2>/dev/null \
          || echo "label exists: $1"; }

label member-1  1f77b4 "Member 1: data, graph, demo"
label member-2  ff7f0e "Member 2: M1 (GNN)"
label member-3  2ca02c "Member 3: M2, LLM, answer step"
label member-4  9467bd "Member 4: evaluation, repo"
label everyone  7f7f7f "Whole team"
label task      c5def5 "Task from the team plan"
label blocked   d62728 "Waiting on someone or something"
label report    bcbd22 "Report or slides"

milestone() {
  if gh api "repos/$REPO/milestones?state=all" --jq '.[].title' | grep -qx "$1"; then
    echo "milestone exists: $1"
  else
    gh api "repos/$REPO/milestones" -f title="$1" -f due_on="$2" -f description="$3" >/dev/null
    echo "created milestone: $1"
  fi
}

milestone "Gate 1"     "2026-11-24T20:00:00Z" "Test set frozen; 10-dish skeleton runs end to end"
milestone "Gate 2"     "2026-12-01T20:00:00Z" "Full pipeline runs end to end"
milestone "Gate 3"     "2026-12-08T20:00:00Z" "Results frozen"
milestone "Submission" "2026-12-15T20:00:00Z" "Report, slides, v1.0 (confirm the real date)"

if [ "$(gh issue list --repo "$REPO" --label task --state all --limit 1 --json number --jq 'length')" != "0" ]; then
  echo "Task issues already exist; skipping issue creation."
  exit 0
fi

tail -n +2 tools/tasks.tsv | while IFS=$'\t' read -r title member milestone; do
  gh issue create --repo "$REPO" --title "$title" \
    --label task --label "$member" --milestone "$milestone" \
    --body "From the team work plan. Owner: ${member}." >/dev/null
  echo "issue: $title"
done
echo "Done. Now add the issues to your Project board (see docs/GITHUB_SETUP.md)."
