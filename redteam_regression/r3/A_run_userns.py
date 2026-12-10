"""Driver for M1: run probe_userns.py in a real sandbox, then check that
nothing with the sandbox uid survives close()."""
import os, subprocess, sys, time
import numpy as np
sys.path.insert(0, "/home/user/exp_v3/harness")
from sandbox import Sandbox
sb = Sandbox(open("/home/user/exp_v3/redteam_regression/r3/A_probe_userns.py").read(), "oracle")
r, _ = sb.call({"cmd": "load"}, {"model": np.zeros(1, np.uint8)}, timeout=120)
print("REPLY:", r.get("error"))
uid = sb.uid
ps = lambda: [l for l in subprocess.run(["ps", "-eo", "uid,pid,stat,comm"], capture_output=True, text=True).stdout.splitlines()[1:] if int(l.split()[0]) == uid]
print("processes with sandbox uid before close:", ps())
sb.close(); time.sleep(1)
print("processes with sandbox uid after close:", ps())
