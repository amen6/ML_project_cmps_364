#!/usr/bin/env bash
# Hide the test-question files in THIS clone, so neither you nor any AI agent working in it can
# read them by accident before you are allowed to (docs/LEAKAGE.md rule 20).
#
#   bash tools/hide_test_set.sh member1   # Jad: until his 40 blind answers are handed in (Mon Nov 30)
#   bash tools/hide_test_set.sh member3   # Moussa: until the final M2 checkpoints (Sun Dec 6)
#   bash tools/hide_test_set.sh status    # say what is hidden in this clone
#   bash tools/hide_test_set.sh off       # show everything again (only once you are allowed)
#
# Run it in EVERY clone you use: your laptop once, and every new Colab session (Colab clones
# fresh each time). It uses git's sparse checkout: the files stay in the repository and in
# every merge, they are just never written to your disk. merge, pull, commit and push work as
# usual. Works with git 2.25 or newer (Colab has 2.34).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

# The answer key: questions with their references, and the hand-read allergen table.
TEST_FILES=(
  /data/test/questions.jsonl
  /data/test/consistency.jsonl
  /data/test/unanswerable.jsonl
  /data/test/allergen_table.csv
)
# Run files show which dishes and facts the test questions are about (Member 3 only).
RUN_FILES=/results/runs/

sc_file="$(git rev-parse --git-path info/sparse-checkout)"
mode="${1:-status}"

hidden_now() {
  if [ "$(git config --get core.sparseCheckout || true)" = "true" ] && [ -f "$sc_file" ]; then
    grep '^!' "$sc_file" | sed 's/^!//'
  fi
}

case "$mode" in
  member1|member3)
    if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
      echo "You have uncommitted changes. Commit (or 'git stash') first, then run this again."
      exit 1
    fi
    patterns=('/*')
    for f in "${TEST_FILES[@]}"; do patterns+=("!$f"); done
    if [ "$mode" = "member3" ]; then patterns+=("!$RUN_FILES"); fi
    git config core.sparseCheckout true
    git config core.sparseCheckoutCone false
    mkdir -p "$(dirname "$sc_file")"
    printf '%s\n' "${patterns[@]}" > "$sc_file"
    git read-tree -mu HEAD
    echo "Hidden in this clone ($mode):"
    hidden_now | sed 's/^/  /'
    ;;
  off)
    git sparse-checkout disable
    echo "Nothing is hidden any more in this clone."
    ;;
  status)
    list="$(hidden_now)"
    if [ -z "$list" ]; then
      echo "Nothing is hidden in this clone."
    else
      echo "Hidden in this clone:"
      echo "$list" | sed 's/^/  /'
      for f in "${TEST_FILES[@]}"; do
        if [ -e ".$f" ]; then echo "WARNING: .$f is on disk although it should be hidden"; fi
      done
    fi
    ;;
  *)
    echo "usage: bash tools/hide_test_set.sh member1|member3|status|off"
    exit 2
    ;;
esac
