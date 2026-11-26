#!/usr/bin/env bash
# Set up labels, milestones and task issues with the GitHub CLI. Repository admin runs it.
# Run from the repo root after `gh auth login`:   bash tools/setup_github.sh
#
# Safe to re-run at any time:
#   * labels and milestones are created, or updated to the descriptions and dates below
#   * open issues listed in tools/tasks_obsolete.txt are closed with a comment
#   * an issue is created only if no issue with the same title exists yet, so tasks added
#     to tools/tasks.tsv later are created on the next run and nothing is duplicated
#   * an existing issue whose owner or milestone changed in tools/tasks.tsv is relabelled
#     and moved (the team split of Nov 25 moved some tasks; docs/ROLES.md)
set -euo pipefail

REPO="${REPO:-amen6/ML_project_cmps_364}"

# --force updates the colour and description of a label that already exists
label() { gh label create "$1" --repo "$REPO" --color "$2" --description "$3" --force >/dev/null
          echo "label: $1"; }

label member-1  1f77b4 "Jad: data and graph (branch data-kg)"
label member-2  ff7f0e "Jouni: M1, the GNN (branch m1-gnn)"
label member-3  2ca02c "Moussa: M2 and the question path (branch m2-retriever)"
label member-4  9467bd "Amen: systems and evaluation (branch qa-eval)"
label everyone  7f7f7f "Whole team"
label task      c5def5 "Task from the team plan"
label blocked   d62728 "Waiting on someone or something"
label report    bcbd22 "Report or slides"
label bug       d73a4a "Bug in a file someone else owns"
label decision  fbca04 "Needs a team decision (log it in docs/DECISIONS.md)"
label shared    0e8a16 "Changes a shared file (shared/ branch, two approvals)"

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

# Calendar of Nov 25 (docs/DECISIONS.md D13). Gates are at 8 pm Beirut (18:00 UTC).
milestone "Gate 1"     "2026-11-29T18:00:00Z" "Sun Nov 29: data and test sets frozen (gate1-data); graph v0; skeleton runs. Captain: Amen"
milestone "Gate 2"     "2026-12-03T18:00:00Z" "Thu Dec 3: full pipeline with trained models; LLM decision. Captain: Jad"
milestone "Gate 3"     "2026-12-08T18:00:00Z" "Tue Dec 8: results frozen (gate3-results). Captain: Jouni"
milestone "Submission" "2026-12-14T18:00:00Z" "Mon Dec 14: report, slides, tag v1.0. Captain: Moussa"

# Close open issues whose task was dropped by the data plan of Nov 25 (tools/tasks_obsolete.txt).
grep -v '^#' tools/tasks_obsolete.txt | tr -d '\r' | while IFS= read -r title; do
  [ -z "$title" ] && continue
  gh issue list --repo "$REPO" --state open --limit 500 --json number,title \
    --jq ".[] | select(.title==\"$title\") | .number" | while read -r n; do
      gh issue close "$n" --repo "$REPO" \
        --comment "Replaced in the Nov 25 updates (docs/DECISIONS.md D1-D21); the work is in a task of tools/tasks.tsv." >/dev/null
      echo "closed obsolete: #$n $title"
    done
done

# one line per existing issue: number <TAB> title <TAB> owner labels <TAB> milestone ("-" if none)
existing="$(gh issue list --repo "$REPO" --state all --limit 500 --json number,title,labels,milestone \
  --jq '.[] | [(.number | tostring), .title,
               ([.labels[].name | select(startswith("member-") or . == "everyone")] | join(",")
                | if . == "" then "-" else . end),
               (.milestone.title // "-")] | @tsv')"

# tr -d '\r' guards against a tasks.tsv saved with Windows line endings
tail -n +2 tools/tasks.tsv | tr -d '\r' | while IFS=$'\t' read -r title member milestone || [ -n "$title" ]; do
  [ -z "$title" ] && continue
  line="$(awk -F'\t' -v t="$title" '$2 == t { print; exit }' <<<"$existing")"
  if [ -n "$line" ]; then
    IFS=$'\t' read -r num _ owners ms <<<"$line"
    if [ "$owners" != "$member" ]; then
      args=(--add-label "$member")
      for o in ${owners//,/ }; do
        [ "$o" != "-" ] && [ "$o" != "$member" ] && args+=(--remove-label "$o")
      done
      gh issue edit "$num" --repo "$REPO" "${args[@]}" >/dev/null
      echo "moved: #$num $title -> $member"
    fi
    if [ "$ms" != "$milestone" ]; then
      gh issue edit "$num" --repo "$REPO" --milestone "$milestone" >/dev/null
      echo "milestone: #$num $title -> $milestone"
    fi
    continue
  fi
  gh issue create --repo "$REPO" --title "$title" \
    --label task --label "$member" --milestone "$milestone" \
    --body "From the team plan. Owner: ${member}. The task, its inputs, outputs and checks are in that member's playbook (docs/members/), under the same title." >/dev/null
  echo "created: $title"
done
echo "Done. New issues are added to the Project board automatically if its auto-add workflow is on."
