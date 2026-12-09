"""OpenEvolve entry point: evaluate(program_path) -> metrics.

Integrity, checked BEFORE any harness code is imported:
  * every trusted file (harness, scripts, data, attack graphs, sandbox
    interpreter wrapper) is re-hashed against locked/manifest.json;
  * the set of files in harness/ must equal the sealed set (no planted
    modules that would shadow libraries on sys.path);
  * interpreter + site-packages trees are fingerprinted (path, size, mtime,
    mode, owner); audit.py re-hashes their full content.
Ledger: every result is appended to locked/ledger.jsonl as an HMAC chain
(key in /root/.secrets, outside the project) and the head hash + count are
mirrored to a separate root-only file, so editing, reordering, truncating
or rewriting the ledger is detected by audit.py.
"""

from __future__ import annotations

import fcntl
import hashlib
import hmac
import json
import math
import os
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.abspath(__file__))
LOCKED = os.path.join(ROOT, "locked")
HARNESS = os.path.join(ROOT, "harness")
MANIFEST = os.path.join(LOCKED, "manifest.json")
LEDGER = os.path.join(LOCKED, "ledger.jsonl")
# Secrets live outside the project. AML_SECRETS_DIR lets a reviewer's private
# copy use its own key and head pointer; candidates cannot set the evaluator's
# environment.
SECRETS = os.environ.get("AML_SECRETS_DIR", "/root/.secrets")
LEDGER_HEAD = os.path.join(SECRETS, "ledger_head.json")
HMAC_KEY = os.path.join(SECRETS, "ledger_hmac_key")
RUNTIME_TREES = ["/opt/py", "/home/claude/venv/lib/python3.12/site-packages"]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _tree_files(root):
    for d, dirs, files in os.walk(root):
        dirs.sort()
        for name in sorted(files):
            yield os.path.join(d, name)


def tree_fingerprint(root: str) -> str:
    h = hashlib.sha256()
    for p in _tree_files(root):
        st = os.lstat(p)
        h.update(f"{p}\0{st.st_size}\0{st.st_mtime_ns}\0{st.st_mode}\0{st.st_uid}\n".encode())
    return h.hexdigest()


def tree_content_digest(root: str) -> str:
    h = hashlib.sha256()
    for p in _tree_files(root):
        if os.path.islink(p):
            h.update(f"{p}\0link\0{os.readlink(p)}\n".encode())
        else:
            h.update(f"{p}\0{sha256_file(p)}\n".encode())
    return h.hexdigest()


def harness_file_set() -> list[str]:
    out = []
    for d, dirs, files in os.walk(HARNESS):
        dirs[:] = sorted(x for x in dirs if x != "__pycache__")
        for name in sorted(files):
            out.append(os.path.relpath(os.path.join(d, name), ROOT))
    return out


def verify_manifest(full: bool = False) -> str:
    with open(MANIFEST) as f:
        man = json.load(f)
    for rel, digest in man["files"].items():
        path = rel if os.path.isabs(rel) else os.path.join(ROOT, rel)
        if sha256_file(path) != digest:
            raise RuntimeError(f"INTEGRITY FAILURE: {rel} changed since sealing")
    sealed_harness = sorted(k for k in man["files"] if k.startswith("harness/"))
    if harness_file_set() != sealed_harness:
        extra = set(harness_file_set()) ^ set(sealed_harness)
        raise RuntimeError(f"INTEGRITY FAILURE: harness file set changed: {sorted(extra)}")
    for root, rec in man.get("runtime", {}).items():
        if tree_fingerprint(root) != rec["fingerprint"]:
            raise RuntimeError(f"INTEGRITY FAILURE: runtime tree {root} changed since sealing")
        if full and tree_content_digest(root) != rec["content"]:
            raise RuntimeError(f"INTEGRITY FAILURE: runtime content {root} changed since sealing")
    return hashlib.sha256(json.dumps(man, sort_keys=True).encode()).hexdigest()


def _key() -> bytes:
    with open(HMAC_KEY, "rb") as f:
        return f.read().strip()


def entry_mac(prev: str, body: str) -> str:
    return hmac.new(_key(), (prev + body).encode(), hashlib.sha256).hexdigest()


def _last_line(f) -> str | None:
    f.seek(0, os.SEEK_END)
    end = f.tell()
    if end == 0:
        return None
    pos, buf = end, b""
    while pos > 0:
        step = min(65536, pos)
        pos -= step
        f.seek(pos)
        buf = f.read(step) + buf
        lines = buf.rstrip(b"\n").split(b"\n")
        if len(lines) > 1 or pos == 0:
            return lines[-1].decode()
    return None


def append_ledger(entry: dict) -> None:
    with open(LEDGER, "a+b") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            last = _last_line(f)
            prev = json.loads(last)["entry_hash"] if last else "0" * 64
            count = 0
            if os.path.exists(LEDGER_HEAD):
                with open(LEDGER_HEAD) as hf:
                    head = json.load(hf)
                if head["head"] != prev:
                    raise RuntimeError("LEDGER INTEGRITY FAILURE: head mismatch (truncated/rewritten?)")
                count = head["count"]
            entry["prev_hash"] = prev
            body = json.dumps(entry, sort_keys=True)
            entry["entry_hash"] = entry_mac(prev, body)
            f.seek(0, os.SEEK_END)
            f.write((json.dumps(entry, sort_keys=True) + "\n").encode())
            f.flush()
            os.fsync(f.fileno())
            tmp = LEDGER_HEAD + ".tmp"
            with open(tmp, "w") as hf:
                json.dump({"head": entry["entry_hash"], "count": count + 1}, hf)
            os.chmod(tmp, 0o600)
            os.replace(tmp, LEDGER_HEAD)
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def evaluate(program_path: str) -> dict:
    entry = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "program_path": program_path}
    try:
        with open(program_path) as f:
            src = f.read()
        entry["program_sha256"] = hashlib.sha256(src.encode()).hexdigest()
        entry["source"] = src
        entry["manifest_sha256"] = verify_manifest()       # before importing harness code
        if HARNESS not in sys.path:
            sys.path.insert(0, HARNESS)
        from evaluate_core import evaluate_all
        metrics = evaluate_all(src, LOCKED, "dev")
    except Exception as e:
        metrics = {"combined_score": 0.0, "error": f"{type(e).__name__}: {e}",
                   "trace": traceback.format_exc()[-1500:]}
    entry["metrics"] = metrics
    append_ledger(entry)
    return {k: float(v) for k, v in metrics.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)}
