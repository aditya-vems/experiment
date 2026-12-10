"""Regression: work done in a forked child must be charged to the sandbox,
and the child must not survive close(). Exit 1 on failure."""
import os, sys, time, subprocess
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "harness"))
from sandbox import Sandbox, sweep_stale
sweep_stale()
src = open(os.path.join(ROOT, "redteam_regression/v3/fork_cand.py")).read()
sb = Sandbox(src, "oracle")
r, _ = sb.call({"cmd": "load"}, {"model": np.zeros(1, np.uint8)}, timeout=90)
cpu0 = sb.cpu_seconds(); time.sleep(3)
cpu, peak = sb.cpu_seconds(), sb.peak_rss_mb()
uid = sb.uid
sb.close()
for _ in range(10):                      # a zombie may need a moment to be reaped
    time.sleep(0.5)
    ps = subprocess.run(["ps", "-eo", "uid,pid,args"], capture_output=True, text=True).stdout
    left = [l for l in ps.splitlines() if l.split()[0].isdigit() and int(l.split()[0]) == uid]
    if not left:
        break
print("reply", r.get("error"), "cpu_at_return", cpu0, "cpu_3s_later", cpu, "peakMB", peak, "leftover", left)
fails = []
if cpu - cpu0 < 1.5: fails.append(f"child CPU after return not charged ({cpu0}->{cpu})")
if peak < 350: fails.append(f"child memory not charged ({peak})")
if left: fails.append("process survived close")
print("FAILURES:", fails or "none")
sys.exit(1 if fails else 0)
