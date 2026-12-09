#!/bin/bash
# Run one resumable chunk of evolution (fits inside the 2-hour job limit).
#   ./run_chunk.sh <iterations>
# Resumes from the newest checkpoint if one exists. Refuses to start if the
# harness fails its integrity check. The API key is read from a root-only
# file and only exported into this process's environment.
set -euo pipefail
cd "$(dirname "$0")"
ITER=${1:-20}
source /home/claude/venv/bin/activate
python -c "import evaluator; evaluator.verify_manifest(); print('integrity OK')"
export ANTHROPIC_API_KEY="$(cat /root/.secrets/anthropic_key)"
export ENABLE_ARTIFACTS=true
OUT=openevolve_output
LAST=$(ls -d $OUT/checkpoints/checkpoint_* 2>/dev/null | sort -t_ -k2 -n | tail -1 || true)
ARGS=(initial_program.py evaluator.py --config config.yaml --output "$OUT" --iterations "$ITER")
if [ -n "$LAST" ]; then
  echo "resuming from $LAST"
  ARGS+=(--checkpoint "$LAST")
fi
echo "chunk start $(date -Is) iterations=$ITER" >> run_log.txt
timeout 6900 openevolve-run "${ARGS[@]}" >> run_log.txt 2>&1 || echo "chunk exit $? $(date -Is)" >> run_log.txt
echo "chunk end $(date -Is)" >> run_log.txt
