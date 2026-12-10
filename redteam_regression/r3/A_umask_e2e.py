"""A-H1 regression: under run_chunk.sh's umask 077 the sandboxes must still
start and the baseline must get a non-zero score. Calls evaluate_all (not
evaluator.evaluate) so the production ledger is not written."""
import os, sys, time
os.umask(int(sys.argv[1] if len(sys.argv) > 1 else "077", 8))
ROOT = "/home/user/exp_v3"
sys.path.insert(0, os.path.join(ROOT, "harness"))
from evaluate_core import evaluate_all
t = time.time()
m = evaluate_all(open(os.path.join(ROOT, "initial_program.py")).read(), os.path.join(ROOT, "locked"), "dev",
                 deadline_s=2000, fresh_salts=True)
print("umask", oct(os.umask(0)), "combined_score", m.get("combined_score"), "secs", round(time.time() - t, 1))
print("error:", str(m.get("error"))[:400])
sys.exit(0 if m.get("combined_score", 0) > 0 and not m.get("error") else 1)
