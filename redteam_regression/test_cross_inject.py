"""Harness-level test: explain sandbox forges a reply on the oracle sandbox's channel."""
import os; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
sys.path.insert(0, ROOT + "/harness")
import numpy as np
from sandbox import Sandbox
good = open(ROOT + "/redteam_regression/benign.py").read()
evil = open(ROOT + "/redteam_regression/evil_explain.py").read()
A = Sandbox(good, "oracle")
r, _ = A.call({"cmd": "load"}, {"model": np.zeros(1, np.uint8)})
print("oracle load:", r)
B = Sandbox(evil, "explain")
r, _ = B.call({"cmd": "load"}, {"model": np.zeros(1, np.uint8)})
print("explain load:", r)
g = {"num_nodes": 4, "edge_index": np.array([[0,1,2,3,0,1,2],[1,2,3,0,2,3,0]]), "edge_attr": np.zeros((7,5), np.float32)}
from sandbox import graph_arrays
msg, arrs = graph_arrays(g)
r, out = A.call({"cmd": "predict", **msg}, arrs)
print("parent received from 'oracle':", r, out["p"])
A.close(); B.close()
