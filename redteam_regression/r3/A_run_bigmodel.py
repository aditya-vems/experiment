"""Driver for L3: train in a real sandbox (tiny fake graph), apply the
harness's own model checks (evaluate_core.py lines 253-260), then load the
model into a fresh oracle exactly as Fresh() does."""
import sys
import numpy as np
sys.path.insert(0, "/home/user/exp_v3/harness")
import evaluate_core as ec
from sandbox import Sandbox
from static_checks import policy_violations
src = open("/home/user/exp_v3/redteam_regression/r3/A_cand_bigmodel.py").read()
print("policy violations:", policy_violations(src))
ei = np.array([[0, 1], [1, 2]], np.int64); ea = np.zeros((2, 10), np.float32); y = np.zeros(2, np.int64)
arrs = {"tr_edge_index": ei, "tr_edge_attr": ea, "tr_y": y, "va_edge_index": ei, "va_edge_attr": ea,
        "va_y": y, "va_mask": np.ones(2, bool)}
with Sandbox(src, "train") as sb:
    r, out = sb.call({"cmd": "train", "budget_s": 10.0, "seed": 1, "num_nodes": 3}, arrs, timeout=120)
m = out.get("model")
print("train ok:", r.get("ok"), "| model dtype", m.dtype, "| model_arr.size", m.size, "| real bytes", m.nbytes)
print("harness check `model_arr.size > MAX_MODEL_BYTES` (64 MiB):", m.size > ec.MAX_MODEL_BYTES,
      "-> accepted; res['model_bytes'] would be", int(m.size))
try:
    ec.Fresh(src, m, None)
except Exception as e:
    print("oracle load:", str(e)[:120])
