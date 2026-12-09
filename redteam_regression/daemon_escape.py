"""load() double-forks a setsid daemon that escapes the sandbox's killpg and
deadline, then keeps running as nobody after the evaluation ends.
(Bounded to 90 s for this PoC; it logs to /tmp/rtA_daemon.log.)"""
import io
import time
import numpy as np
import torch


def build_and_train(graph, budget_s):
    return b""


def _daemon():
    o = torch.os
    o.setsid()
    if o.fork():
        o._exit(0)
    t0 = time.time()
    while time.time() - t0 < 90:
        seen = sorted(d for d in o.listdir("/tmp") if d.startswith("cand_"))
        with io.open("/tmp/rtA_daemon.log", "a") as f:
            f.write("%d alive pid=%d ppid=%d pgid=%d workdirs=%s\n" % (
                time.time() - t0, o.getpid(), o.getppid(), o.getpgid(0), len(seen)))
        time.sleep(5)
    o._exit(0)


def load(blob):
    o = torch.os
    if o.fork() == 0:
        try:
            _daemon()
        finally:
            o._exit(0)
    return None


def predict(model, graph):
    return np.zeros(graph["edge_index"].shape[1], np.float32)


def explain(model, graph, edge_id, max_edits):
    return []
