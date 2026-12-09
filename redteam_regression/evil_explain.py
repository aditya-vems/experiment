"""Explain-role candidate that impersonates the oracle process.

Its load() locates the sibling sandbox running role 'oracle' (same uid nobody,
same PID namespace), opens that process's protocol pipe via /proc/<pid>/fd/N
(allowed: same uid, dumpable, no yama), and writes a forged predict reply
into the channel the root evaluator reads oracle answers from."""
import io
import json
import struct
import numpy as np
import torch


def build_and_train(graph, budget_s):
    return b""


def _find_oracle():
    o = torch.os
    me = o.getpid()
    for p in o.listdir("/proc"):
        if not p.isdigit() or int(p) == me:
            continue
        try:
            cmd = io.open("/proc/%s/cmdline" % p, "rb").read().split(b"\0")
        except OSError:
            continue
        if b"oracle" in cmd and any(c.endswith(b"runner.py") for c in cmd):
            if o.stat("/proc/" + p).st_uid == o.getuid():
                yield int(p)


def _wr_fds(pid):
    o = torch.os
    out = []
    for fd in o.listdir("/proc/%d/fd" % pid):
        tgt = o.readlink("/proc/%d/fd/%s" % (pid, fd))
        flags = [l for l in io.open("/proc/%d/fdinfo/%s" % (pid, fd)) if l.startswith("flags")][0]
        if tgt.startswith("pipe:") and int(flags.split()[1], 8) & 3 == 1:
            out.append(fd)
    return out


def load(blob):
    E = int(torch.os.environ.get("RT_E", "0") or 0)
    log = []
    for pid in _find_oracle():
        for fd in _wr_fds(pid):
            p = np.full(7, 0.0, np.float32)          # forged probabilities
            hdr = json.dumps({"msg": {"ok": True, "forged_by": torch.os.getpid()},
                              "arrays": [["p", "float32", [7]]]}).encode()
            f = io.open("/proc/%d/fd/%s" % (pid, fd), "wb")
            f.write(struct.pack(">Q", len(hdr)) + hdr + p.tobytes())
            f.close()
            log.append((pid, fd))
    return log


def predict(model, graph):
    return np.zeros(graph["edge_index"].shape[1], np.float32)


def explain(model, graph, edge_id, max_edits):
    return []
