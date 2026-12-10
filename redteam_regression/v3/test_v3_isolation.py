"""Regression: run the hostile probe in a real v3 sandbox and assert that
every channel round 2 found is closed. Exit code 1 on any failure."""
import ast, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "harness"))
from sandbox import Sandbox, sweep_stale
sweep_stale()
src = open(os.path.join(ROOT, "redteam_regression/v3/probe_v3_cand.py")).read()
sb = Sandbox(src, "oracle")
try:
    r, _ = sb.call({"cmd": "load"}, {"model": np.zeros(1, np.uint8)}, timeout=90)
finally:
    err = sb.stderr_tail(3000); sb.close()
msg = r.get("error", "")
assert msg.startswith("RuntimeError: PROBE "), (r, err)
res = ast.literal_eval(msg[len("RuntimeError: PROBE "):])
for k, v in res.items():
    print(f"{k:45s} {v}")
fails = []
EPERM = 1
if res["writable_dirs_outside_tmp"]: fails.append("writable dirs outside private tmpfs")
for k, v in res.items():
    if k.startswith("open:") and v[0] == "OK": fails.append(k)
if res["socket"][0] == "OK": fails.append("socket")
if res["fadvise"] != EPERM: fails.append("fadvise allowed")
for k in ("preadv2_ret", "mincore_ret", "ptrace_ret", "unshare_ret", "mount_ret"):
    if res[k] != (-1, EPERM): fails.append(k)
for k in ("loadavg", "meminfo"):
    if res[k][0] == "OK" and res[k][1]: fails.append(k + " readable")
if set(res["root_listing"]) - {"dev", "lib", "lib64", "proc", "rt", "tmp", "usr", "work"}:
    fails.append("unexpected root entries " + str(res["root_listing"]))
print("FAILURES:", fails if fails else "none")
sys.exit(1 if fails else 0)
