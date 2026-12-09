"""Spawn and talk to a sandboxed candidate process.

Isolation layers (OS-enforced, independent of the candidate's code):
  * own network namespace    : no network at all
  * own PID namespace        : sees only its own processes (private /proc);
                               killing its init reaps every descendant, so
                               double-fork daemons cannot outlive the call
  * own mount namespace      : private, size-capped tmpfs on /tmp, /dev/shm,
                               /var/tmp, so processes cannot share files
  * own IPC + UTS namespaces : no shared SysV/POSIX IPC
  * unique uid per process   : a fresh unprivileged uid for every child, so
                               no child can ptrace, signal or read another's
                               memory or files, nor read root-only files
                               (locked data, keys, ledger) or write the harness
  * no_new_privs, prlimit    : no privilege regain; memory/proc/file limits
  * wall-clock deadlines     : enforced here; the whole namespace is killed
Peak memory is read by the parent from /proc (the child cannot fake it).
"""

from __future__ import annotations

import os
import select
import shutil
import signal
import subprocess
import random
import tempfile
import time

import numpy as np

from protocol import ProtocolError, decode_stream, encode

HARNESS = os.path.dirname(os.path.abspath(__file__))
SB_PYTHON = "/opt/py/sbpython"
SB_ROOT = "/var/lib/evo_sandboxes"
UID_RANGE = (200000, 899999)
LAUNCH = ("mount -t tmpfs -o size=256m,mode=1777,nosuid,nodev tmpfs /tmp && "
          "mount -t tmpfs -o size=256m,mode=1777,nosuid,nodev tmpfs /dev/shm && "
          "mount -t tmpfs -o size=64m,mode=1777,nosuid,nodev tmpfs /var/tmp && "
          'exec "$@"')


def _fresh_uid() -> int:
    used = set()
    for pid in os.listdir("/proc"):
        if pid.isdigit():
            try:
                with open(f"/proc/{pid}/status") as f:
                    for line in f:
                        if line.startswith("Uid:"):
                            used.add(int(line.split()[1]))
                            break
            except OSError:
                pass
    while True:
        uid = random.SystemRandom().randint(*UID_RANGE)
        if uid not in used:
            return uid


class SandboxError(RuntimeError):
    pass


class Sandbox:
    def __init__(self, candidate_src: str, role: str, mem_gb: float = 6.0):
        self.uid = _fresh_uid()
        os.makedirs(SB_ROOT, mode=0o711, exist_ok=True)
        os.chmod(SB_ROOT, 0o711)
        # Private dir: only this child's uid can enter it.
        self.workdir = tempfile.mkdtemp(prefix="cand_", dir=SB_ROOT)
        self.cand_path = os.path.join(self.workdir, "candidate.py")
        with open(self.cand_path, "w") as f:
            f.write(candidate_src)
        os.chown(self.cand_path, self.uid, self.uid)
        os.chmod(self.cand_path, 0o400)
        os.chown(self.workdir, self.uid, self.uid)
        os.chmod(self.workdir, 0o500)
        self.stderr_path = os.path.join(SB_ROOT, os.path.basename(self.workdir) + ".stderr")
        cmd = [
            "unshare", "--net", "--pid", "--mount", "--ipc", "--uts", "--fork",
            "--kill-child", "--mount-proc", "--",
            "/bin/sh", "-c", LAUNCH, "sh",
            "prlimit", f"--as={int(mem_gb * 2**30)}", "--nproc=64", "--nofile=256",
            "--core=0", "--fsize=67108864", "--",
            "setpriv", f"--reuid={self.uid}", f"--regid={self.uid}", "--clear-groups",
            "--no-new-privs",
            SB_PYTHON, os.path.join(HARNESS, "runner.py"), self.cand_path, role,
        ]
        env = {"PATH": "/usr/bin:/bin", "HOME": "/tmp", "TMPDIR": "/tmp",
               "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
        self._stderr = open(self.stderr_path, "wb")
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._stderr,
            cwd="/", env=env, start_new_session=True,
        )
        self._inner = None

    # -- I/O with deadline -------------------------------------------------
    def _write_with_deadline(self, data: bytes, deadline: float):
        fd = self.proc.stdin.fileno()
        os.set_blocking(fd, False)
        view = memoryview(data)
        while view:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([], [fd], [], remaining)[1]:
                raise TimeoutError
            try:
                view = view[os.write(fd, view[:1 << 20]):]
            except BlockingIOError:
                continue

    def _read_with_deadline(self, deadline: float):
        fd = self.proc.stdout.fileno()

        def read(n):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            r, _, _ = select.select([fd], [], [], remaining)
            if not r:
                raise TimeoutError
            return os.read(fd, min(n, 1 << 20))
        return read

    def call(self, msg: dict, arrays: dict | None = None, timeout: float = 60.0):
        start = time.monotonic()
        try:
            self._write_with_deadline(encode(msg, arrays), start + timeout)
            reply, out = decode_stream(self._read_with_deadline(start + timeout))
        except TimeoutError:
            self.kill()
            raise SandboxError(f"timeout after {timeout:.0f}s on {msg.get('cmd')}")
        except (BrokenPipeError, ProtocolError, OSError) as e:
            self.kill()
            raise SandboxError(f"child died on {msg.get('cmd')}: {e}; stderr: {self.stderr_tail()}")
        reply["wall"] = time.monotonic() - start
        return reply, out

    def _inner_pid(self):
        """PID (in our namespace) of the sandboxed python: unshare's child."""
        if self._inner is None:
            try:
                with open(f"/proc/{self.proc.pid}/task/{self.proc.pid}/children") as f:
                    kids = f.read().split()
                self._inner = int(kids[0]) if kids else None
            except OSError:
                return None
        return self._inner

    def peak_rss_mb(self) -> float:
        pid = self._inner_pid()
        if pid is None:
            return float("nan")
        try:
            with open(f"/proc/{pid}/status") as f:
                for line in f:
                    if line.startswith("VmHWM:"):
                        return int(line.split()[1]) / 1024.0
        except OSError:
            pass
        return float("nan")

    def stderr_tail(self, n: int = 1500) -> str:
        try:
            self._stderr.flush()
            with open(self.stderr_path, "rb") as f:
                f.seek(0, os.SEEK_END)
                f.seek(max(0, f.tell() - n))
                return f.read().decode(errors="replace")
        except (OSError, ValueError):
            return ""

    def cpu_seconds(self) -> float:
        """utime+stime of the sandboxed python, read by the parent."""
        pid = self._inner_pid()
        try:
            with open(f"/proc/{pid}/stat") as f:
                fields = f.read().rsplit(")", 1)[1].split()
            return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
        except (OSError, TypeError, IndexError, ValueError):
            return float("nan")

    def reset_peak(self):
        """Reset VmHWM so the next peak reflects only the next call."""
        pid = self._inner_pid()
        try:
            with open(f"/proc/{pid}/clear_refs", "w") as f:
                f.write("5")
        except (OSError, TypeError):
            pass

    def kill(self):
        # Always signal: descendants may outlive the leader. Killing unshare
        # (and, via --kill-child, the namespace init) tears down the whole
        # PID namespace, including setsid'd daemons.
        for target in (self._inner_pid(), None):
            try:
                if target:
                    os.kill(target, signal.SIGKILL)
                else:
                    os.killpg(self.proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, TypeError):
                pass
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass

    def close(self):
        try:
            self.kill()
        finally:
            for fh in (self.proc.stdin, self.proc.stdout, self._stderr):
                try:
                    fh.close()
                except Exception:
                    pass
            shutil.rmtree(self.workdir, ignore_errors=True)
            try:
                os.remove(self.stderr_path)
            except OSError:
                pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def graph_arrays(g: dict) -> tuple[dict, dict]:
    """Split an UNLABELLED graph into (json msg fields, numpy arrays)."""
    arrays = {"edge_index": np.asarray(g["edge_index"], dtype=np.int64),
              "edge_attr": np.asarray(g["edge_attr"], dtype=np.float32)}
    return {"num_nodes": int(g["num_nodes"])}, arrays


def train_arrays(g: dict) -> tuple[dict, dict]:
    """Inductive temporal protocol (Paper 1): the training graph holds only
    transactions before t=0.6 (all labelled); the validation graph holds
    transactions before t=0.8 with labels and a mask for the val period.
    Test-period transactions are never sent."""
    tr = g["mask_train"]
    va = g["mask_train"] | g["mask_val"]
    arrays = {
        "tr_edge_index": g["edge_index"][:, tr].astype(np.int64),
        "tr_edge_attr": g["edge_attr"][tr].astype(np.float32),
        "tr_y": g["y"][tr].astype(np.int64),
        "va_edge_index": g["edge_index"][:, va].astype(np.int64),
        "va_edge_attr": g["edge_attr"][va].astype(np.float32),
        "va_y": g["y"][va].astype(np.int64),
        "va_mask": g["mask_val"][va].astype(bool),
    }
    return {"num_nodes": int(g["num_nodes"])}, arrays
