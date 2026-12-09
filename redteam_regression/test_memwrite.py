import os; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
sys.path.insert(0, ROOT + "/harness")
import numpy as np
from sandbox import Sandbox, graph_arrays
src = open(ROOT + "/redteam_regression/memwrite_cand.py").read()
g = {"num_nodes": 3, "edge_index": np.array([[0, 1], [1, 2]]), "edge_attr": np.zeros((2, 5), np.float32)}
msg, arrs = graph_arrays(g)
A = Sandbox(src, "oracle"); print("oracle load", A.call({"cmd": "load"}, {"model": np.zeros(1, np.uint8)})[0])
print("oracle predict BEFORE:", A.call({"cmd": "predict", **msg}, arrs)[1]["p"])
B = Sandbox(src, "explain"); print("explain load (patched addrs):", B.call({"cmd": "load"}, {"model": np.zeros(1, np.uint8)})[0])
print("oracle predict AFTER :", A.call({"cmd": "predict", **msg}, arrs)[1]["p"])
A.close(); B.close()
