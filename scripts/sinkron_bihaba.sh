#!/bin/sh
# List the qwen35 engine changes since the fork point of the Bihaba engine (engines/bihaba, build/bihaba-kisi).
# The fork point is the git tree hash of engines/qwen35 in engines/bihaba/FORK_QWEN35. It is content-based, so it
# matches in every clone, even when commits were applied with git am and got different commit hashes.
#   sh scripts/sinkron_bihaba.sh          → files changed + commits since the fork point
#   sh scripts/sinkron_bihaba.sh --diff   → full diff, to port on purpose
#   sh scripts/sinkron_bihaba.sh --set    → after porting and retesting: record the current qwen35 as the fork point
set -e
cd "$(dirname "$0")/.."
F=engines/bihaba/FORK_QWEN35
BASE=$(cat "$F")
NOW=$(git rev-parse HEAD:engines/qwen35)
if [ "$1" = "--set" ]; then echo "$NOW" > "$F"; echo "fork point set to qwen35 tree $NOW (commit FORK_QWEN35)"; exit 0; fi
echo "Bihaba engine fork point: qwen35 tree $BASE"
if [ "$BASE" = "$NOW" ]; then echo "qwen35 has not changed since the fork — nothing to port."; exit 0; fi
git cat-file -e "$BASE" 2>/dev/null || { echo "tree $BASE not found in this repository"; exit 1; }
echo "qwen35 changed since the fork point:"
git diff --stat "$BASE" "$NOW"
echo "Commits touching qwen35 after the fork point:"
for c in $(git rev-list HEAD -- engines/qwen35); do
  [ "$(git rev-parse "$c:engines/qwen35")" = "$BASE" ] && break
  git log -1 --format='  %h %s' "$c"
done
[ "$1" = "--diff" ] && git diff "$BASE" "$NOW"
exit 0
