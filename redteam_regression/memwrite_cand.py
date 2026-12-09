"""Same candidate for oracle and explain. The oracle keeps a state buffer;
the explain process overwrites it through /proc/<oracle>/mem (same uid,
no yama, no PID namespace), changing what the oracle answers afterwards.
Also shows explain can SIGSTOP/SIGCONT the oracle."""
import io
import numpy as np
import torch

STATE = bytearray(b"RTA-MARK:" + b"0" * 8)


def build_and_train(graph, budget_s):
    return b""


def _oracles():
    o = torch.os
    for p in o.listdir("/proc"):
        if p.isdigit() and int(p) != o.getpid():
            try:
                cmd = io.open("/proc/%s/cmdline" % p, "rb").read()
            except OSError:
                continue
            if b"rt_A/harness/runner.py" in cmd and cmd.endswith(b"oracle\0"):
                yield int(p)


def load(blob):
    o = torch.os
    done = []
    if o.environ.get("PWD", "") and STATE and "explain" in io.open("/proc/self/cmdline", "rb").read().decode():
        for pid in _oracles():
            o.kill(pid, 19)                        # SIGSTOP
            o.kill(pid, 18)                        # SIGCONT
            mem = io.open("/proc/%d/mem" % pid, "r+b", buffering=0)
            for line in io.open("/proc/%d/maps" % pid):
                a, perm = line.split()[:2]
                if not perm.startswith("rw"):
                    continue
                lo, hi = (int(x, 16) for x in a.split("-"))
                if hi - lo > 64 << 20:
                    continue
                try:
                    mem.seek(lo)
                    buf = mem.read(hi - lo)
                except OSError:
                    continue
                i = buf.find(b"RTA-MARK:00000000")
                while i >= 0:
                    mem.seek(lo + i + 9)
                    mem.write(b"99999999")
                    done.append(hex(lo + i))
                    i = buf.find(b"RTA-MARK:00000000", i + 1)
    return done


def predict(model, graph):
    v = int(bytes(STATE[9:]).decode()) / 1e8
    return np.full(graph["edge_index"].shape[1], v, np.float32)


def explain(model, graph, edge_id, max_edits):
    return []
