"""The read-only runtime image every sandbox runs on (harness v3).

IMAGE (a tmpfs, read-only once built) holds everything a candidate process
can read:
    py/       the CPython tree the sandbox runs (copy of /opt/py/<python>)
    site/     CPU-only torch + numpy (copy of /opt/sbenv site-packages)
    lib/, lib64/, usr/lib/   the host shared libraries those need (via ldd)
    harness/  sbstart.py, runner.py, protocol.py
    sbin/     sbinit (compiled launcher)
Because the image is tmpfs and the machine has no swap, its pages are never
evicted: page-cache residency cannot carry information between sandboxes.

Integrity: the source trees are verified against the sealed manifest
(full content) before copying; after the build the image's own content
digest is stored root-only, and evaluate() recomputes it every time.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess

IMAGE = "/var/lib/evo_runtime"
STAMP = "/var/lib/evo_runtime.stamp.json"      # root-only, outside the image
PY_SRC = "/opt/py/cpython-3.12.13-linux-x86_64-gnu"
SITE_SRC = "/opt/sbenv/lib/python3.12/site-packages"
HARNESS = os.path.dirname(os.path.abspath(__file__))
IMAGE_FILES = ("sbstart.py", "runner.py", "protocol.py")
SIZE = "2g"


def _files(root):
    for d, dirs, files in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x != "__pycache__")
        for name in sorted(files):
            if not name.endswith(".pyc"):
                yield os.path.join(d, name)


def tree_digest(root: str, include_pyc: bool = False) -> str:
    """Content digest (paths relative to root). Bytecode excluded unless asked."""
    h = hashlib.sha256()
    walker = _all_files(root) if include_pyc else _files(root)
    for p in walker:
        rel = os.path.relpath(p, root)
        if os.path.islink(p):
            h.update(f"{rel}\0link\0{os.readlink(p)}\n".encode())
        else:
            with open(p, "rb") as f:
                d = hashlib.sha256()
                for c in iter(lambda: f.read(1 << 20), b""):
                    d.update(c)
            h.update(f"{rel}\0{d.hexdigest()}\0{oct(os.lstat(p).st_mode)}\n".encode())
    return h.hexdigest()


def _all_files(root):
    for d, dirs, files in os.walk(root):
        dirs.sort()
        for name in sorted(files):
            yield os.path.join(d, name)


def _needed_libs():
    """Host shared libraries the interpreter and compiled extensions link to."""
    objs = [os.path.join(PY_SRC, "bin", "python3.12")]
    for d, _, files in os.walk(SITE_SRC):
        objs += [os.path.join(d, f) for f in files if ".so" in f]
    libs = set()
    for o in objs:
        out = subprocess.run(["ldd", o], capture_output=True, text=True).stdout
        for line in out.splitlines():
            parts = line.split()
            path = parts[2] if "=>" in parts and len(parts) > 2 else (parts[0] if parts and parts[0].startswith("/") else None)
            if path and path.startswith(("/lib", "/usr/lib")) and os.path.exists(path):
                libs.add(path)
    return sorted(libs)


def mounted() -> bool:
    with open("/proc/self/mounts") as f:
        return any(line.split()[1] == IMAGE for line in f)


def build(expected: dict, sbinit_path: str) -> dict:
    """Build (or rebuild) the image. `expected` maps source tree -> sealed digest."""
    for src, digest in expected.items():
        got = tree_digest(src)
        if got != digest:
            raise RuntimeError(f"INTEGRITY FAILURE: {src} differs from the seal")
    if mounted():
        subprocess.run(["umount", "-l", IMAGE], check=True)
    os.makedirs(IMAGE, exist_ok=True)
    subprocess.run(["mount", "-t", "tmpfs", "-o", f"size={SIZE},mode=0755,nosuid,nodev",
                    "tmpfs", IMAGE], check=True)
    shutil.copytree(PY_SRC, os.path.join(IMAGE, "py"), symlinks=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copytree(SITE_SRC, os.path.join(IMAGE, "site"), symlinks=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for lib in _needed_libs():
        dst = os.path.join(IMAGE, lib.lstrip("/"))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(os.path.realpath(lib), dst)
    os.makedirs(os.path.join(IMAGE, "harness"))
    for f in IMAGE_FILES:
        shutil.copy2(os.path.join(HARNESS, f), os.path.join(IMAGE, "harness", f))
    os.makedirs(os.path.join(IMAGE, "sbin"))
    shutil.copy2(sbinit_path, os.path.join(IMAGE, "sbin", "sbinit"))
    py = os.path.join(IMAGE, "py", "bin", "python3.12")
    # fixed hash seed + no test packages: their .pyc (never imported) were not
    # byte-reproducible between builds (marshal output varies)
    subprocess.run([py, "-s", "-P", "-m", "compileall", "-q", "-j", "4", "-x", r"/tests?/", os.path.join(IMAGE, "site"),
                    os.path.join(IMAGE, "py", "lib", "python3.12"), os.path.join(IMAGE, "harness")],
                   check=False, capture_output=True, env={"PYTHONHASHSEED": "0", "PATH": "/usr/bin:/bin"})
    subprocess.run(["chmod", "-R", "a+rX,go-w", IMAGE], check=True)
    subprocess.run(["mount", "-o", "remount,ro,nosuid,nodev", IMAGE], check=True)
    stamp = {"image_digest": tree_digest(IMAGE, include_pyc=True), "sources": expected}
    fd = os.open(STAMP, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(stamp, f)
    return stamp


def verify(sealed: dict) -> str:
    """Raise unless the mounted image is read-only and its full content digest
    equals the digest recorded in the sealed manifest (sealed = {"sources":
    ..., "image_digest": ...}); the root-only stamp is only a cross-check."""
    if not mounted():
        raise RuntimeError("INTEGRITY FAILURE: runtime image not mounted")
    with open("/proc/self/mounts") as f:
        opts = [line.split()[3] for line in f if line.split()[1] == IMAGE][-1]
    if "ro" not in opts.split(","):
        raise RuntimeError("INTEGRITY FAILURE: runtime image is writable")
    with open(STAMP) as f:
        stamp = json.load(f)
    if stamp["sources"] != sealed["sources"] or stamp["image_digest"] != sealed["image_digest"]:
        raise RuntimeError("INTEGRITY FAILURE: runtime image built from other sources")
    d = tree_digest(IMAGE, include_pyc=True)
    if d != sealed["image_digest"]:
        raise RuntimeError("INTEGRITY FAILURE: runtime image content changed")
    return d
