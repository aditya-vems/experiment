#!/bin/bash
# Run one resumable chunk of evolution (fits inside the 2-hour job limit).
#   ./run_chunk.sh <iterations>
# Resumes from the newest checkpoint. Refuses to start if the run was halted
# (locked/HALT) or the full audit (ledger chain, manifest, runtime content,
# sandbox image) fails. The API key is read from a root-only file and only
# exported into this process's environment. Exit codes: 0 ok, 3 refused,
# otherwise openevolve-run's (70 = evaluator halted on an integrity failure).
set -euo pipefail
umask 077
cd "$(dirname "$0")"
ITER=${1:-20}
unset AML_SECRETS_DIR AML_REVIEW_COPY PYTHONPATH PYTHONHOME PYTHONSTARTUP
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPYCACHEPREFIX=/var/lib/evo_pycache
rm -rf "$PYTHONPYCACHEPREFIX"; mkdir -m 700 "$PYTHONPYCACHEPREFIX"
source /home/claude/venv/bin/activate
if [ -e locked/HALT ]; then echo "run halted: $(cat locked/HALT)" | tee -a run_log.txt; exit 3; fi
# the sandbox image lives in tmpfs and is lost on a container restart:
# rebuild it; build_runtime.py refuses unless it reproduces the sealed digest
# round 3 (A-I3): the root-run steps before the full audit execute only
# files whose hashes match the sealed manifest
python -I - <<'PYEOF' || { echo "pre-audit hash check FAILED $(date -Is)" >> run_log.txt; exit 3; }
import hashlib, json, sys
man = json.load(open("locked/manifest.json"))["files"]
for f in ("build_runtime.py", "harness/runtime_image.py", "harness/sandbox.py", "harness/protocol.py",
          "harness/sbinit.c", "audit.py", "evaluator.py"):
    if hashlib.sha256(open(f, "rb").read()).hexdigest() != man.get(f):
        sys.exit(f"{f} does not match the seal")
PYEOF
if ! mountpoint -q /var/lib/evo_runtime; then
  echo "runtime image missing (container restart?): rebuilding $(date -Is)" >> run_log.txt
  python build_runtime.py >> run_log.txt 2>&1 || { echo "runtime rebuild FAILED" >> run_log.txt; exit 3; }
fi
python -c "import sys; sys.path.insert(0,'harness'); import sandbox; sandbox.sweep_stale()"
python audit.py > audit_last.txt 2>&1 || { echo "audit FAILED $(date -Is)" >> run_log.txt; cat audit_last.txt >> run_log.txt; exit 3; }
export ANTHROPIC_API_KEY="$(cat /root/.secrets/anthropic_key)"
export ENABLE_ARTIFACTS=true
OUT=openevolve_output
mkdir -p "$OUT"; chmod 700 "$OUT"
LAST=$(ls -d "$OUT"/checkpoints/checkpoint_* 2>/dev/null | awk -F_ '{print $NF" "$0}' | sort -n | tail -1 | cut -d' ' -f2- || true)
ARGS=(initial_program.py evaluator.py --config config.yaml --output "$OUT" --iterations "$ITER")
if [ -n "$LAST" ]; then
  echo "resuming from $LAST"
  ARGS+=(--checkpoint "$LAST")
fi
echo "chunk start $(date -Is) iterations=$ITER resume=${LAST:-none}" >> run_log.txt
RC=0
timeout 6900 python evo_run.py "${ARGS[@]}" >> run_log.txt 2>&1 || RC=$?
python -c "import sys; sys.path.insert(0,'harness'); import sandbox; sandbox.sweep_stale()" || true
# round 3 (D3-5): an integrity HALT inside an OpenEvolve worker kills only
# that worker; the chunk must still report it
if [ -e locked/HALT ]; then RC=70; echo "HALT: $(cat locked/HALT)" >> run_log.txt; fi
echo "chunk end $(date -Is) exit=$RC" >> run_log.txt
exit $RC
