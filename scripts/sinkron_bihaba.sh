#!/bin/sh
# List the qwen35 engine changes since the fork point of the Bihaba engine (engines/bihaba, build/bihaba-kisi).
#   sh scripts/sinkron_bihaba.sh          → list of commits + files changed
#   sh scripts/sinkron_bihaba.sh --diff   → full diff, to port on purpose (then retest and update the fork-qwen35 line)
set -e
cd "$(dirname "$0")/.."
BASE=$(sed -n 's/.*fork-qwen35: \([0-9a-f]*\)).*/\1/p' engines/bihaba/main.mm | head -1)
[ -n "$BASE" ] || { echo "fork point not found in engines/bihaba/main.mm"; exit 1; }
echo "Bihaba engine fork point: qwen35 @ $BASE"
N=$(git rev-list --count "$BASE"..HEAD -- engines/qwen35)
if [ "$N" = "0" ]; then echo "qwen35 has not changed since the fork — nothing to port."; exit 0; fi
echo "$N qwen35 commit(s) since then:"
git log --oneline "$BASE"..HEAD -- engines/qwen35
git diff --stat "$BASE"..HEAD -- engines/qwen35
[ "$1" = "--diff" ] && git diff "$BASE"..HEAD -- engines/qwen35
exit 0
