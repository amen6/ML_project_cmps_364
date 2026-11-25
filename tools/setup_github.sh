#!/usr/bin/env bash
# Set up labels, milestones and task issues with the GitHub CLI. Repository admin runs it.
# Run from the repo root after `gh auth login`:   bash tools/setup_github.sh
#
# Safe to re-run at any time:
#   * existing labels are skipped; existing milestones get the due dates below
#   * open issues listed in tools/tasks_obsolete.txt are closed with a comment
#   * an issue is created only if no issue with the same title exists yet, so tasks added
#     to tools/tasks.tsv later are created on the next run and nothing is duplicated.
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
label bug       d73a4a "Bug in a file someone else owns"
label decision  fbca04 "Needs a team decision (log it in docs/DECISIONS.md)"

milestone() {
  # create the milestone, or move an existing one to the new due date
  local num
  num="$(gh api "repos/$REPO/milestones?state=all" --jq ".[] | select(.title==\"$1\") | .number")"
  if [ -n "$num" ]; then
    gh api -X PATCH "repos/$REPO/milestones/$num" -f due_on="$2" -f description="$3" >/dev/null
    echo "updated milestone: $1 (due $2)"
  else
    gh api "repos/$REPO/milestones" -f title="$1" -f due_on="$2" -f description="$3" >/dev/null
    echo "created milestone: $1"
  fi
}

# Gate 1 moved to Sat Nov 28 with the data plan (docs/DECISIONS.md D13).
milestone "Gate 1"     "2026-11-28T20:00:00Z" "Test set frozen; graph v0; 10-dish skeleton runs end to end"
milestone "Gate 2"     "2026-12-01T20:00:00Z" "Full pipeline runs end to end; last moment to switch LLM"
milestone "Gate 3"     "2026-12-08T20:00:00Z" "Results frozen"
milestone "Submission" "2026-12-15T20:00:00Z" "Report, slides, v1.0 (confirm the real date)"

# Close open issues whose task was dropped by the data plan of Nov 25 (tools/tasks_obsolete.txt).
grep -v '^#' tools/tasks_obsolete.txt | tr -d '\r' | while IFS= read -r title; do
  [ -z "$title" ] && continue
  gh issue list --repo "$REPO" --state open --limit 500 --json number,title \
    --jq ".[] | select(.title==\"$title\") | .number" | while read -r n; do
      gh issue close "$n" --repo "$REPO" \
        --comment "Obsolete after the data plan of Nov 25 (docs/DECISIONS.md D1-D18)." >/dev/null
      echo "closed obsolete: #$n $title"
    done
done

existing="$(gh issue list --repo "$REPO" --state all --limit 500 --json title --jq '.[].title')"

# tr -d '\r' guards against a tasks.tsv saved with Windows line endings
tail -n +2 tools/tasks.tsv | tr -d '\r' | while IFS=$'\t' read -r title member milestone || [ -n "$title" ]; do
  [ -z "$title" ] && continue
  if grep -qxF "$title" <<<"$existing"; then
    echo "exists: $title"
    continue
  fi
  gh issue create --repo "$REPO" --title "$title" \
    --label task --label "$member" --milestone "$milestone" \
    --body "From the team work plan (docs/ROLES.md). Owner: ${member}." >/dev/null
  echo "created: $title"
done
echo "Done. New issues are added to the Project board automatically if its auto-add workflow is on."
