"""A5/D-08/C1: the CPU limit kills over-budget training; the whole-evaluation
deadline returns a failure (never a partial score) and leaves no sandbox."""
import os, sys, time, subprocess
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "harness"))
import evaluate_core as ec, sandbox as sbx
src = open(os.path.join(ROOT, "redteam_regression/r2/slow_cand.py")).read()
fails = []
t = time.time()
ec.TRAIN_CPU_LIMIT_S = 20                     # test scale (real: 1.25*200+30)
r = ec.evaluate_all(src, os.path.join(ROOT, "locked"), "dev")
print("cpu-limit run:", round(time.time() - t, 1), "s", r.get("error"))
if "CPU limit" not in str(r.get("error")) or r["combined_score"] != 0: fails.append("CPU limit not enforced")
ec.TRAIN_CPU_LIMIT_S = 10_000
t = time.time()
r = ec.evaluate_all(src, os.path.join(ROOT, "locked"), "dev", deadline_s=15)
dt = time.time() - t
print("deadline run:", round(dt, 1), "s", r)
if not r.get("timeout") or r["combined_score"] != 0 or dt > 40: fails.append("deadline not enforced")
if sbx._LIVE: fails.append("live sandboxes left")
left = [d for d in os.listdir(sbx.SB_ROOT) if d.startswith("sb_")]
if left: fails.append(f"workdirs left: {left}")
print("FAILURES:", fails or "none"); sys.exit(1 if fails else 0)
