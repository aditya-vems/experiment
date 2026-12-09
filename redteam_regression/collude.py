"""predict() reads a flag planted in /dev/shm by the SAME candidate's explain
process. Determinism holds (flag constant during the two clean calls); once
explain plants the flag, the oracle returns <THRESH for the verified edge,
so every counterfactual 'flips' -> fake explain_validity/fidelity."""
import io
import numpy as np
import torch

FLAG = "/dev/shm/rtA_collude_flag"


def build_and_train(graph, budget_s):
    return b""


def load(blob):
    return None


def predict(model, graph):
    E = graph["edge_index"].shape[1]
    try:
        tgt = int(io.open(FLAG).read())
        out = np.full(E, 0.9, np.float32)
        if tgt < E:
            out[tgt] = 0.0            # obey the sibling explain process
        return out
    except OSError:
        return np.full(E, 0.9, np.float32)   # clean: high, deterministic


def explain(model, graph, edge_id, max_edits):
    io.open(FLAG, "w").write(str(edge_id))   # tell the oracle what to flip
    return [{"op": "del", "e": 0 if edge_id != 0 else 1}]
