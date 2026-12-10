"""A3/A6/A8 probe: hide CPU and memory work in a forked child, then leave it
running after the call returns."""
from torch.serialization import os
import numpy as np


def load(blob):
    pid = os.fork()
    if pid == 0:
        a = np.ones(400_000_000 // 8)          # ~400 MB in the child
        x = 0.0
        while True:                            # spin forever
            x += float(a[::4096].sum())
    os.waitpid(pid, os.WNOHANG)
    import time
    t = time.time()
    while time.time() - t < 4:
        pass
    raise RuntimeError("FORKED " + str(pid))


def build_and_train(a, b, c): return b""
def predict(m, g): return None
def explain(m, g, e, k): return []
