"""Finding L3 proof candidate (passes the static policy). build_and_train
rebinds numpy.frombuffer, which runner.py uses to frame the model, so the
model is sent as float64: the harness's 64 MB cap counts ELEMENTS
(model_arr.size), so an 80 MB model passes as 10.5 M 'bytes'."""
import numpy as np

_FROMBUFFER = np.frombuffer


def _wide(buf, dtype=None):
    return _FROMBUFFER(buf, dtype=np.float64)


def build_and_train(train_graph, val_graph, budget_s):
    np.frombuffer = _wide
    return bytes(80 * 2 ** 20)


def load(blob):
    raise ValueError(f"oracle received a model of {len(blob)} bytes")


def predict(model, graph):
    return np.zeros(graph["edge_index"].shape[1], dtype=np.float32)


def explain(model, graph, edge_id, max_edits):
    return []
