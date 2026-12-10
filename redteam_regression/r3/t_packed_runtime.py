"""A-M1 regression: hidden code in a pickled blob must not run inside a
sandbox even when it passes the static policy (split literal, positional
allow_pickle, torch.load default). Pass = load fails for every variant."""
import os, sys
import numpy as np
sys.path.insert(0, "/home/user/exp_v3/harness")
from sandbox import Sandbox, SandboxError
D = os.path.dirname(os.path.abspath(__file__))
fails = []
for name in ("packed_split.py", "packed_torch.py"):
    sb = Sandbox(open(os.path.join(D, name)).read(), "oracle")
    try:
        r, _ = sb.call({"cmd": "load"}, {"model": np.zeros(1, np.uint8)}, timeout=120)
        ok = bool(r.get("ok")); err = str(r.get("error"))[:200]
    except SandboxError as e:
        ok, err = False, str(e)[:200]
    finally:
        sb.close()
    print(name, "loaded" if ok else "REFUSED", err)
    if ok:
        fails.append(name)
print("FAILURES:", fails or "none"); sys.exit(1 if fails else 0)
