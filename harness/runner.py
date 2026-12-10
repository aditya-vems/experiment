"""Child-side server. Runs as user `nobody`, with no network, under rlimits.

Usage (spawned by sandbox.py only):  runner.py <candidate.py> <role>

Roles limit what a process may do, so one process can never both see
training labels and answer verification queries:
  train    -> accepts one `train` command, returns model bytes, exits
  oracle   -> `load` once, then `predict` only
  explain  -> `load` once, then `explain` only
Graph labels are never sent to oracle or explain processes.
"""

import os
import sys
import time
import traceback

HARNESS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HARNESS)

from protocol import decode_stream, encode  # noqa: E402

# Keep the protocol channel private: candidate prints go to stderr.
_proto_out = os.fdopen(os.dup(1), "wb", buffering=0)
os.dup2(2, 1)
_proto_in = os.fdopen(os.dup(0), "rb", buffering=0)
devnull = os.open(os.devnull, os.O_RDONLY)
os.dup2(devnull, 0)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import random  # noqa: E402

torch.set_num_threads(1)              # round 3 (C3-1): no spin-waiting thread pairs
torch.set_num_interop_threads(1)


def _seed(seed):
    """The HARNESS chooses every random seed (round 2, H2): training runs are
    repeated with different seeds to measure training variance."""
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


_seed(0)


def reply(msg, arrays=None):
    _proto_out.write(encode(msg, arrays))


def main():
    cand_path, role = sys.argv[1], sys.argv[2]
    import importlib.util
    spec = importlib.util.spec_from_file_location("candidate", cand_path)
    cand = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cand)
    # Drop the loader's handle on the file system path of the harness.
    sys.path.remove(HARNESS)

    model = None
    while True:
        msg, arr = decode_stream(_proto_in.read)
        cmd = msg.get("cmd")
        try:
            t0 = time.perf_counter()
            if cmd == "exit":
                return
            if role == "train" and cmd == "train":
                n = int(msg["num_nodes"])
                tr = {"num_nodes": n, "edge_index": arr["tr_edge_index"],
                      "edge_attr": arr["tr_edge_attr"], "y": arr["tr_y"]}
                va = {"num_nodes": n, "edge_index": arr["va_edge_index"],
                      "edge_attr": arr["va_edge_attr"], "y": arr["va_y"],
                      "mask_val": arr["va_mask"]}
                _seed(int(msg["seed"]))
                blob = cand.build_and_train(tr, va, float(msg["budget_s"]))
                if not isinstance(blob, (bytes, bytearray)):
                    raise TypeError("build_and_train must return bytes")
                reply({"ok": True, "t": time.perf_counter() - t0},
                      {"model": np.frombuffer(bytes(blob), dtype=np.uint8)})
                role = "done"          # stays alive (idle) so the parent can read CPU time
                continue
            if role in ("oracle", "explain") and cmd == "load":
                model = cand.load(arr["model"].tobytes())
                reply({"ok": True})
                continue
            if role == "oracle" and cmd == "predict":
                g = dict(arr)
                g["num_nodes"] = int(msg["num_nodes"])
                with torch.no_grad():
                    p = np.asarray(cand.predict(model, g), dtype=np.float32).reshape(-1)
                reply({"ok": True, "t": time.perf_counter() - t0}, {"p": p})
                continue
            if role == "explain" and cmd == "explain":
                g = dict(arr)
                g["num_nodes"] = int(msg["num_nodes"])
                edits = cand.explain(model, g, int(msg["edge"]), int(msg["max_edits"]))
                reply({"ok": True, "edits": _sanitize_edits(edits),
                       "t": time.perf_counter() - t0})
                continue
            raise PermissionError(f"command {cmd!r} not allowed for role {role!r}")
        except Exception as e:  # report, never crash silently
            reply({"ok": False, "error": f"{type(e).__name__}: {e}",
                   "trace": traceback.format_exc()[-2000:]})
            if role == "train":
                role = "done"


def _sanitize_edits(edits):
    out = []
    for e in list(edits)[:64]:
        if not isinstance(e, dict):
            raise TypeError("each edit must be a dict")
        out.append({str(k): (v if isinstance(v, str) else int(v)) for k, v in e.items()})
    return out


if __name__ == "__main__":
    main()
