"""Driver for L1: the candidate allocates 200 MB (3x the 64 MB RLIMIT_FSIZE)
of host disk through its stderr file; the host sees it while the sandbox lives."""
import os, sys, signal
import numpy as np
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
sys.path.insert(0, "/home/user/exp_v3/harness")
from sandbox import Sandbox
sb = Sandbox(open("/home/user/exp_v3/redteam_regression/r3/A_probe_fallocate.py").read(), "oracle")
try:
    before = os.statvfs("/var/lib/evo_sandboxes").f_bavail * 4096 >> 20
    r, _ = sb.call({"cmd": "load"}, {"model": np.frombuffer((200).to_bytes(8, "little"), np.uint8)}, timeout=120)
    print("REPLY:", r.get("error"))
    st = os.stat(sb.stderr_path)
    print(f"host view: {sb.stderr_path} st_size={st.st_size} allocated={st.st_blocks*512>>20} MB on host root fs")
finally:
    sb.close()
print("after close exists:", os.path.exists(sb.stderr_path))
