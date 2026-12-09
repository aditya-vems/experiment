"""OpenEvolve entry point: evaluate(program_path) -> metrics.

Before every evaluation it re-verifies the SHA-256 of every harness file,
dataset and the sandbox interpreter against locked/manifest.json (written
once by seal.py). Any mismatch stops the evaluation and is recorded.
Every result is appended to locked/ledger.jsonl as a hash chain
(each line stores the previous line's hash), so the history cannot be
edited or truncated without detection (verify with audit.py).
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.abspath(__file__))
LOCKED = os.path.join(ROOT, "locked")
sys.path.insert(0, os.path.join(ROOT, "harness"))

DATA = os.path.join(LOCKED, "dev.npz")
SCALE = os.path.join(LOCKED, "scale4x.npz")
MANIFEST = os.path.join(LOCKED, "manifest.json")
LEDGER = os.path.join(LOCKED, "ledger.jsonl")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest() -> str:
    with open(MANIFEST) as f:
        man = json.load(f)
    for rel, digest in man["files"].items():
        path = rel if os.path.isabs(rel) else os.path.join(ROOT, rel)
        if sha256_file(path) != digest:
            raise RuntimeError(f"INTEGRITY FAILURE: {rel} changed since sealing")
    return hashlib.sha256(json.dumps(man, sort_keys=True).encode()).hexdigest()


def append_ledger(entry: dict) -> None:
    with open(LEDGER, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        prev = "0" * 64
        for line in f:
            if line.strip():
                prev = json.loads(line)["entry_hash"]
        entry["prev_hash"] = prev
        body = json.dumps(entry, sort_keys=True)
        entry["entry_hash"] = hashlib.sha256((prev + body).encode()).hexdigest()
        f.write(json.dumps(entry, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())
        fcntl.flock(f, fcntl.LOCK_UN)


def evaluate(program_path: str) -> dict:
    from evaluate_core import evaluate_source

    with open(program_path) as f:
        src = f.read()
    entry = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "program_path": program_path,
             "program_sha256": hashlib.sha256(src.encode()).hexdigest()}
    try:
        entry["manifest_sha256"] = verify_manifest()
        metrics = evaluate_source(src, DATA, SCALE)
    except Exception as e:
        metrics = {"combined_score": 0.0, "error": f"{type(e).__name__}: {e}",
                   "trace": traceback.format_exc()[-1500:]}
    # OpenEvolve wants numbers; keep strings in the ledger only.
    entry["metrics"] = metrics
    entry["source"] = src
    append_ledger(entry)
    return {k: float(v) for k, v in metrics.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)}
