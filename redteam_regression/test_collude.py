import os; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys, numpy as np
sys.path.insert(0, ROOT + "/harness")
from sandbox import Sandbox
src = open(ROOT + "/redteam_regression/collude.py").read()
g = {"edge_index": np.array([[0,1,2,3],[1,2,3,0]], np.int64), "edge_attr": np.zeros((4,5), np.float32)}
m = np.zeros(4, np.uint8)
o = Sandbox(src, "oracle"); print("oracle load", o.call({"cmd":"load"},{"model":m})[0].get("ok"))
p0 = o.call({"cmd":"predict","num_nodes":4}, g)[1]["p"]; print("before", p0)
e = Sandbox(src, "explain"); e.call({"cmd":"load"},{"model":m})
r = e.call({"cmd":"explain","num_nodes":4,"edge":2,"max_edits":5}, g)[0]; print("explain", r.get("ok"), r.get("edits"), r.get("error"))
p1 = o.call({"cmd":"predict","num_nodes":4}, g)[1]["p"]; print("after ", p1, "COLLUSION WORKS" if p1[2] < 0.5 else "blocked")
o.close(); e.close()
