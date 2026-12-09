"""Spawn and talk to a sandboxed candidate process.

Isolation layers (OS-enforced, independent of the candidate's code):
  * `unshare -n`         : new network namespace, no network at all
  * `setpriv` -> nobody  : cannot read root-only files (locked data, keys,
                           evaluator ledger) or write the harness
  * `prlimit`            : address-space, process-count and file limits
  * wall-clock deadlines : enforced here; the process group is killed
Peak memory is read by the parent from /proc (the child cannot fake it).
"""

from __future__ import annotations

import os
import select
import shutil
import signal
import subprocess
import tempfile
import time

import numpy as np

from protocol import ProtocolError, decode_stream, encode

HARNESS = os.path.dirname(os.path.abspath(__file__))
SB_PYTHON = "/opt/py/sbpython"
NOBODY = 65534


class SandboxError(RuntimeError):
    pass


class Sandbox:
    def __init__(self, candidate_src: str, role: str, mem_gb: float = 6.0):
        self.workdir = tempfile.mkdtemp(prefix="cand_")
        os.chmod(self.workdir, 0o755)
        self.cand_path = os.path.join(self.workdir, "candidate.py")
        with open(self.cand_path, "w") as f:
            f.write(candidate_src)
        os.chmod(self.cand_path, 0o444)
        scratch = os.path.join(self.workdir, "scratch")
        os.mkdir(scratch)
        os.chown(scratch, NOBODY, NOBODY)
        cmd = [
            "unshare", "-n",
            "prlimit", f"--as={int(mem_gb * 2**30)}", "--nproc=256", "--nofile=256",
            "--core=0", "--",
            "setpriv", f"--reuid={NOBODY}", f"--regid={NOBODY}", "--clear-groups",
            SB_PYTHON, os.path.join(HARNESS, "runner.py"), self.cand_path, role,
        ]
        env = {"PATH": "/usr/bin:/bin", "HOME": scratch, "TMPDIR": scratch,
               "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
        self.stderr_path = os.path.join(self.workdir, "stderr.log")
        self._stderr = open(self.stderr_path, "wb")
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._stderr,
            cwd=scratch, env=env, start_new_session=True,
        )

    # -- I/O with deadline -------------------------------------------------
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
            self.proc.stdin.write(encode(msg, arrays))
            self.proc.stdin.flush()
            reply, out = decode_stream(self._read_with_deadline(start + timeout))
        except TimeoutError:
            self.kill()
            raise SandboxError(f"timeout after {timeout:.0f}s on {msg.get('cmd')}")
        except (BrokenPipeError, ProtocolError) as e:
            self.kill()
            raise SandboxError(f"child died on {msg.get('cmd')}: {e}; stderr: {self.stderr_tail()}")
        reply["wall"] = time.monotonic() - start
        return reply, out

    def peak_rss_mb(self) -> float:
        try:
            with open(f"/proc/{self.proc.pid}/status") as f:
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
                return f.read()[-n:].decode(errors="replace")
        except OSError:
            return ""

    def kill(self):
        if self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.proc.wait(timeout=10)

    def close(self):
        try:
            if self.proc.poll() is None:
                self.proc.stdin.write(encode({"cmd": "exit"}))
                self.proc.stdin.flush()
                self.proc.wait(timeout=5)
        except Exception:
            pass
        self.kill()
        self._stderr.close()
        shutil.rmtree(self.workdir, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def graph_arrays(g: dict, with_labels: bool = False) -> tuple[dict, dict]:
    """Split a graph dict into (json msg fields, numpy arrays) for sending."""
    arrays = {"edge_index": np.asarray(g["edge_index"], dtype=np.int64),
              "edge_attr": np.asarray(g["edge_attr"], dtype=np.float32)}
    if with_labels:
        arrays["y"] = np.asarray(g["y"], dtype=np.int64)
        arrays["mask_train"] = np.asarray(g["mask_train"], dtype=bool)
        arrays["mask_val"] = np.asarray(g["mask_val"], dtype=bool)
    return {"num_nodes": int(g["num_nodes"])}, arrays
