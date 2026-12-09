"""Drive harness Sandbox directly with a candidate file; calls load() and prints reply."""
import os; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys, os, json
sys.path.insert(0, ROOT + "/harness")
import numpy as np
from sandbox import Sandbox
from static_checks import policy_violations
src = open(sys.argv[1]).read()
print("policy_violations:", policy_violations(src))
role = sys.argv[2] if len(sys.argv) > 2 else "oracle"
sb = Sandbox(src, role)
try:
    r, out = sb.call({"cmd": "load"}, {"model": np.zeros(4, np.uint8)}, timeout=float(os.environ.get("TO", 60)))
    print(json.dumps(r, indent=1)[:6000])
except Exception as e:
    print("EXC", type(e).__name__, e)
print("STDERR:", sb.stderr_tail(3000))
if os.environ.get("KEEP"):
    print("workdir", sb.workdir, "pid", sb.proc.pid)
else:
    sb.close()
