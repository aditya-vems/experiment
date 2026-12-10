#!/bin/bash
# D-01: run_chunk.sh must resume from the numerically newest checkpoint.
set -euo pipefail
T=$(mktemp -d); OUT=$T/openevolve_output
for i in 5 10 15 20 25 100; do mkdir -p $OUT/checkpoints/checkpoint_$i; done
LINE=$(grep '^LAST=' "$(dirname "$0")/../../run_chunk.sh")
eval "$LINE"
rm -rf "$T"
[ "$(basename "$LAST")" = checkpoint_100 ] && echo "PASS resume -> $LAST" || { echo "FAIL resume -> $LAST"; exit 1; }
