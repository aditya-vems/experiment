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
# round 3 (D3-1): the evaluator's own interpreter tree (stdlib, lib-dynload)
# is sealed too, not only the sandbox copy /opt/py
RUNTIME_TREES = ["/opt/py", "/home/claude/venv/lib/python3.12/site-packages",
                 os.path.realpath(sys.base_prefix)]
HALT_FILE = os.path.join(LOCKED, "HALT")
# The evaluator process must never read or write bytecode next to sources:
# run_chunk.sh sets PYTHONDONTWRITEBYTECODE=1 and a private, freshly wiped
# PYTHONPYCACHEPREFIX, so stale or planted .pyc files in the shared venv are
# never loaded. Fingerprints therefore exclude __pycache__/ and *.pyc.
PYCACHE_PREFIX = "/var/lib/evo_pycache"
EVAL_DEADLINE_S = 2000.0       # below config.yaml evaluator.timeout (2400)
FEATURE_KEYS = ("explain_score", "robust_pr_auc")


class IntegrityError(RuntimeError):
    """Harness, data, runtime or ledger no longer match the seal: stop the run."""


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _tree_files(root):
    for d, dirs, files in os.walk(root):
        # round 3 (D3-2): only __pycache__ directories are skipped (the
        # evaluator never reads them: private PYTHONPYCACHEPREFIX); a .pyc or
        # .pyo anywhere else is importable and therefore hashed
        dirs[:] = sorted(x for x in dirs if x != "__pycache__")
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


def interpreter_record() -> dict:
    exe = os.path.realpath(sys.executable)
    return {"executable": exe, "sha256": sha256_file(exe), "version": sys.version}


def check_process_flags() -> None:
    if not sys.flags.dont_write_bytecode or sys.pycache_prefix != PYCACHE_PREFIX:
        raise IntegrityError("INTEGRITY FAILURE: evaluator must run with PYTHONDONTWRITEBYTECODE=1 "
                             f"and PYTHONPYCACHEPREFIX={PYCACHE_PREFIX} (use run_chunk.sh)")
    if SECRETS != "/root/.secrets" and not os.environ.get("AML_REVIEW_COPY"):
        raise IntegrityError("INTEGRITY FAILURE: AML_SECRETS_DIR override outside a review copy")


def verify_manifest(full: bool = False) -> str:
    try:
        return _verify_manifest(full)
    except IntegrityError:
        raise
    except Exception as e:                      # missing file, unreadable manifest, ...
        raise IntegrityError(f"INTEGRITY FAILURE: {type(e).__name__}: {e}") from e


def _verify_manifest(full: bool) -> str:
    if os.path.exists(HALT_FILE):
        raise IntegrityError("INTEGRITY FAILURE: run halted earlier (locked/HALT present)")
    with open(MANIFEST) as f:
        man = json.load(f)
    rec = man.get("interpreter")
    if rec is None or interpreter_record() != rec:
        raise IntegrityError("INTEGRITY FAILURE: evaluator interpreter differs from the sealed one")
    for rel, digest in man["files"].items():
        path = rel if os.path.isabs(rel) else os.path.join(ROOT, rel)
        if sha256_file(path) != digest:
            raise IntegrityError(f"INTEGRITY FAILURE: {rel} changed since sealing")
    sealed_harness = sorted(k for k in man["files"] if k.startswith("harness/"))
    if harness_file_set() != sealed_harness:
        extra = set(harness_file_set()) ^ set(sealed_harness)
        raise IntegrityError(f"INTEGRITY FAILURE: harness file set changed: {sorted(extra)}")
    for root, rec in man.get("runtime", {}).items():
        if tree_fingerprint(root) != rec["fingerprint"]:
            raise IntegrityError(f"INTEGRITY FAILURE: runtime tree {root} changed since sealing")
        if full and tree_content_digest(root) != rec["content"]:
            raise IntegrityError(f"INTEGRITY FAILURE: runtime content {root} changed since sealing")
    if HARNESS not in sys.path:
        sys.path.insert(0, HARNESS)
    import runtime_image                      # sealed file, hashed above
    runtime_image.verify(man["runtime_image"])   # sandbox image: mounted ro, full digest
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
            try:
                prev = json.loads(last)["entry_hash"] if last else "0" * 64
            except (ValueError, KeyError, TypeError) as e:     # round 3 (D3-4): torn line
                raise IntegrityError(f"LEDGER INTEGRITY FAILURE: unreadable last entry ({e})")
            count = 0
            if os.path.exists(LEDGER_HEAD):
                with open(LEDGER_HEAD) as hf:
                    head = json.load(hf)
                if head["head"] != prev:
                    raise IntegrityError("LEDGER INTEGRITY FAILURE: head mismatch (truncated/rewritten?)")
                count = head["count"]
            elif last is not None:
                raise IntegrityError("LEDGER INTEGRITY FAILURE: ledger has entries but no head pointer")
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


def _halt(reason: str) -> None:
    """Record the integrity failure and stop the whole OpenEvolve process: a
    tampered harness must never keep producing scores (not even zeros)."""
    try:
        with open(HALT_FILE, "w") as f:
            f.write(time.strftime("%Y-%m-%dT%H:%M:%S") + " " + reason + "\n")
        os.chmod(HALT_FILE, 0o600)
    except Exception:
        pass
    try:
        append_ledger({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": "halt", "reason": reason})
    except Exception:
        pass
    sys.stderr.write("EVALUATOR HALT: " + reason + "\n")
    sys.stderr.flush()
    os._exit(70)


def _as_result(metrics: dict):
    clean = {k: float(v) for k, v in metrics.items()
             if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)}
    if not math.isfinite(float(metrics.get("combined_score", float("nan")))):
        clean["combined_score"] = 0.0
    for k in FEATURE_KEYS:                      # MAP-Elites needs them even on failure
        clean.setdefault(k, 0.0)
    clean.setdefault("combined_score", 0.0)
    arts = {}
    if "error" in metrics:
        arts["error"] = str(metrics["error"])[:2000]
    if "trace" in metrics:
        arts["trace"] = str(metrics["trace"])[-2000:]
    arts["summary"] = ", ".join(f"{k}={clean[k]:.4g}" for k in sorted(clean) if "/" not in k)[:4000]
    try:
        from openevolve.evaluation_result import EvaluationResult
    except ImportError:
        return clean
    return EvaluationResult(metrics=clean, artifacts=arts)


def evaluate(program_path: str):
    entry = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "program_path": program_path,
             "secrets_dir": SECRETS}
    try:
        check_process_flags()
        entry["manifest_sha256"] = verify_manifest()       # before importing harness code
    except IntegrityError as e:
        _halt(str(e))
    try:
        with open(program_path) as f:
            src = f.read()
        entry["program_sha256"] = hashlib.sha256(src.encode()).hexdigest()
        entry["source"] = src
        if HARNESS not in sys.path:
            sys.path.insert(0, HARNESS)
        from evaluate_core import evaluate_all
        metrics = evaluate_all(src, LOCKED, "dev", deadline_s=EVAL_DEADLINE_S, fresh_salts=True)
    except IntegrityError as e:
        _halt(str(e))
    except Exception as e:
        metrics = {"combined_score": 0.0, "error": f"{type(e).__name__}: {e}",
                   "trace": traceback.format_exc()[-1500:]}
    c = metrics.get("combined_score")
    if not isinstance(c, (int, float)) or not math.isfinite(c):
        metrics["error"] = (metrics.get("error", "") + "; non-finite combined_score").lstrip("; ")
        metrics["combined_score"] = 0.0
    entry["metrics"] = metrics
    try:
        append_ledger(entry)
    except IntegrityError as e:
        _halt(str(e))
    return _as_result(metrics)
