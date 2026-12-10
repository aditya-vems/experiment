"""Spawn and talk to a sandboxed candidate process (harness v3).

Isolation (OS-enforced, independent of the candidate's code):
  * fresh net, pid, mount, ipc and uts namespaces: no network, sees only its
    own processes, its namespace dies with it (no surviving daemons)
  * minimal read-only root (pivot_root, see sbinit.c): only the verified
    tmpfs runtime image (runtime_image.py), the candidate file, /dev/null and
    friends, a private /proc with system-wide statistics masked, and private
    size-capped tmpfs scratch (/tmp, /dev/shm). No host path exists inside:
    no project tree, no /run, /var or /home, nothing shared to write to
  * a fresh unprivileged uid, no groups, no capabilities, no_new_privs,
    seccomp deny-list (no ptrace, page-cache probing, namespaces, mounts,
    sockets, io_uring, perf, bpf), rlimits
  * one cgroup per sandbox (cgroup v1): memory and pids limits, a 2-CPU
    quota, and whole-tree CPU time and peak memory accounting read by the
    parent (children and forks are included; the candidate cannot hide work)
  * wall-clock deadlines enforced here; close() kills every task in the cgroup
Sandboxes whose owning evaluator died are swept by sweep_stale().
"""

from __future__ import annotations

import os
import random
import select
import shutil
import signal
import subprocess
import time

import numpy as np

from protocol import ProtocolError, decode_stream, encode
from runtime_image import IMAGE

SB_ROOT = "/var/lib/evo_sandboxes"          # root-only staging (candidate source, stderr)
NEWROOT_BASE = "/var/lib/evo_newroot"       # mount points for the per-sandbox roots
CG_BASE = "/sys/fs/cgroup"
CG_CTRL = ("memory", "cpu", "cpuacct", "pids", "freezer", "cpuset")
SANDBOX_CPUS = "2-3"     # dedicated cores for candidate code (round 2, C1); the
                         # evaluator and OpenEvolve use the others
CG_PARENT = "evo_sandbox"
UID_RANGE = (200000, 899999)
CPU_QUOTA = 2                                # CPUs per sandbox
PIDS_MAX = 128
MASK_PROC = ("loadavg", "stat", "meminfo", "vmstat", "uptime", "diskstats", "interrupts",
             "softirqs", "schedstat", "buddyinfo", "zoneinfo", "slabinfo", "pagetypeinfo",
             "swaps", "locks", "key-users", "timer_list", "sched_debug", "kpageflags",
             "kpagecount", "kpagecgroup", "sysrq-trigger", "kallsyms", "kcore")
MASK_PROC_DIRS = ("pressure", "sys", "irq", "bus", "fs", "driver", "acpi", "scsi", "tty")

LAUNCH = r"""
set -e
umask 022
for c in $CGS; do echo $$ > "$c/tasks"; done
exec unshare --net --pid --mount --ipc --uts --fork --kill-child -- /bin/sh -c '
set -e
R="$1"; SRC="$2"; UID_="$3"; ROLE="$4"; IMG="$5"
mount --make-rprivate /
mount -t tmpfs -o size=8m,mode=0755,nosuid,nodev tmpfs "$R"
mkdir -p "$R/rt" "$R/proc" "$R/dev" "$R/tmp" "$R/dev/shm" "$R/work" "$R/usr"
mount --bind "$IMG" "$R/rt"; mount -o remount,bind,ro,nosuid,nodev "$R/rt"
ln -s rt/lib "$R/lib"; ln -s rt/lib64 "$R/lib64"; ln -s ../rt/usr/lib "$R/usr/lib"
for d in null zero full random urandom; do touch "$R/dev/$d"; mount --bind "/dev/$d" "$R/dev/$d"; done
mount -t tmpfs -o size=256m,mode=1777,nosuid,nodev tmpfs "$R/tmp"
mount -t tmpfs -o size=256m,mode=1777,nosuid,nodev tmpfs "$R/dev/shm"
mount -t tmpfs -o size=4m,mode=0755,nosuid,nodev tmpfs "$R/work"
cp "$SRC" "$R/work/candidate.py"; chown "$UID_:$UID_" "$R/work/candidate.py"
chmod 0400 "$R/work/candidate.py"; mount -o remount,ro,nosuid,nodev "$R/work"
mount -t proc -o nosuid,nodev,noexec,hidepid=2 proc "$R/proc"
for f in $MASKF; do [ -e "$R/proc/$f" ] && mount --bind /dev/null "$R/proc/$f" || true; done
for d in $MASKD; do [ -d "$R/proc/$d" ] && mount -t tmpfs -o size=4k,ro tmpfs "$R/proc/$d" || true; done
exec "$IMG/sbin/sbinit" "$R" "$UID_" "$ROLE"
' sh "$NEWROOT" "$CANDSRC" "$SBUID" "$ROLE" "$IMG"
"""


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


def _cg(ctrl, name=""):
    return os.path.join(CG_BASE, ctrl, CG_PARENT, name)


def _cpuset_parent():
    p = _cg("cpuset")
    os.makedirs(p, exist_ok=True)
    for f, v in (("cpuset.cpus", SANDBOX_CPUS), ("cpuset.mems", "0")):
        if _cg_read(os.path.join(p, f)).strip() != v:
            _cg_write(os.path.join(p, f), v)


def _cg_write(path, value):
    with open(path, "w") as f:
        f.write(str(value))


def _cg_read(path):
    with open(path) as f:
        return f.read()


def _kill_cgroup(name):
    """SIGKILL every task in the sandbox's cgroups, then remove them."""
    for _ in range(50):
        pids = set()
        for c in CG_CTRL:
            try:
                pids.update(int(x) for x in _cg_read(os.path.join(_cg(c, name), "cgroup.procs")).split())
            except OSError:
                pass
        if not pids:
            break
        for p in pids:
            try:
                os.kill(p, signal.SIGKILL)
            except ProcessLookupError:
                pass
        time.sleep(0.05)
    for c in CG_CTRL:
        try:
            os.rmdir(_cg(c, name))
        except OSError:
            pass


def _kill_cgroup_tasks(name):
    for _ in range(50):
        try:
            pids = [int(x) for x in _cg_read(os.path.join(_cg("pids", name), "cgroup.procs")).split()]
        except OSError:
            return
        if not pids:
            return
        for p in pids:
            try:
                os.kill(p, signal.SIGKILL)
            except ProcessLookupError:
                pass
        time.sleep(0.05)


def sweep_stale():
    """Kill and remove sandboxes whose owning evaluator process is gone."""
    for c in CG_CTRL:
        os.makedirs(_cg(c), exist_ok=True)
    try:
        names = os.listdir(_cg("pids"))
    except OSError:
        names = []
    for name in names:
        if not name.startswith("sb_"):
            continue
        try:
            owner = int(name.split("_")[1])
            alive = os.path.exists(f"/proc/{owner}")
        except (IndexError, ValueError):
            alive = False
        if not alive:
            _kill_cgroup(name)
            shutil.rmtree(os.path.join(SB_ROOT, name), ignore_errors=True)
    # workdirs whose cgroup is gone (container restart: cgroups vanish, the
    # disk stays) or that predate this boot (the owner pid may be reused)
    boot = time.time() - float(open("/proc/uptime").read().split()[0])
    try:
        entries = os.listdir(SB_ROOT)
    except OSError:
        entries = []
    for name in entries:
        if not name.startswith("sb_"):
            continue
        path = os.path.join(SB_ROOT, name)
        try:
            owner = int(name.split("_")[1])
            alive = os.path.exists(f"/proc/{owner}") and os.stat(path).st_mtime >= boot
        except (IndexError, ValueError, OSError):
            alive = False
        if not alive:
            _kill_cgroup(name)
            shutil.rmtree(path, ignore_errors=True)
    # empty mount-point dirs whose sandbox is gone (round 3, A-I2); rmdir
    # refuses non-empty or mounted dirs
    try:
        roots = os.listdir(NEWROOT_BASE)
    except OSError:
        roots = []
    for name in roots:
        if name.startswith("sb_") and not os.path.exists(os.path.join(SB_ROOT, name)):
            try:
                os.rmdir(os.path.join(NEWROOT_BASE, name))
            except OSError:
                pass


_DEADLINE = None                              # monotonic time; whole-evaluation deadline


def set_deadline(seconds_from_now):
    """All sandbox calls of one evaluation share this deadline (None = off)."""
    global _DEADLINE
    _DEADLINE = None if seconds_from_now is None else time.monotonic() + seconds_from_now


def deadline_passed() -> bool:
    return _DEADLINE is not None and time.monotonic() >= _DEADLINE


class DeadlineExceeded(Exception):
    """Not a SandboxError on purpose: nothing may catch it and carry on."""


_LIVE: set = set()                             # sandboxes not yet closed


def close_all():
    """Close every sandbox this process still holds (used on any abort path)."""
    for sb in list(_LIVE):
        sb.close()


class Sandbox:
    def __init__(self, candidate_src: str, role: str, mem_gb: float = 5.0):
        if deadline_passed():
            raise DeadlineExceeded("evaluation deadline passed before sandbox start")
        self.uid = _fresh_uid()
        self.name = f"sb_{os.getpid()}_{random.SystemRandom().getrandbits(48):012x}"
        for d in (SB_ROOT, NEWROOT_BASE):
            os.makedirs(d, mode=0o700, exist_ok=True)
            os.chmod(d, 0o700)
        self.workdir = os.path.join(SB_ROOT, self.name)
        os.mkdir(self.workdir, 0o700)
        self.cand_path = os.path.join(self.workdir, "candidate.py")
        with open(self.cand_path, "w") as f:
            f.write(candidate_src)
        self.newroot = os.path.join(NEWROOT_BASE, self.name)
        os.mkdir(self.newroot, 0o700)
        cgs = []
        _cpuset_parent()
        for c in CG_CTRL:
            os.makedirs(_cg(c), exist_ok=True)
            os.mkdir(_cg(c, self.name))
            cgs.append(_cg(c, self.name))
        _cg_write(os.path.join(_cg("cpuset", self.name), "cpuset.cpus"), SANDBOX_CPUS)
        _cg_write(os.path.join(_cg("cpuset", self.name), "cpuset.mems"), "0")
        _cg_write(os.path.join(_cg("memory", self.name), "memory.limit_in_bytes"), int(mem_gb * 2**30))
        _cg_write(os.path.join(_cg("cpu", self.name), "cpu.cfs_period_us"), 100000)
        _cg_write(os.path.join(_cg("cpu", self.name), "cpu.cfs_quota_us"), 100000 * CPU_QUOTA)
        _cg_write(os.path.join(_cg("pids", self.name), "pids.max"), PIDS_MAX)
        self.stderr_path = os.path.join(self.workdir, "stderr.log")
        env = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "CGS": " ".join(cgs),
               "NEWROOT": self.newroot, "CANDSRC": self.cand_path, "SBUID": str(self.uid),
               "ROLE": role, "IMG": IMAGE, "MASKF": " ".join(MASK_PROC),
               "MASKD": " ".join(MASK_PROC_DIRS)}
        self._stderr = open(self.stderr_path, "wb")
        self.proc = subprocess.Popen(["/bin/sh", "-c", LAUNCH], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=self._stderr, cwd="/",
                                     env=env, start_new_session=True)
        _LIVE.add(self)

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

    def _read_with_deadline(self, deadline: float, cpu_limit: float | None = None):
        """Reader that raises TimeoutError at the wall deadline or, if given,
        when the sandbox's total CPU time exceeds cpu_limit seconds."""
        fd = self.proc.stdout.fileno()

        def read(n):
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError
                if cpu_limit is not None and self.cpu_seconds() > cpu_limit:
                    self.cpu_exceeded = True
                    raise TimeoutError
                r, _, _ = select.select([fd], [], [], min(remaining, 1.0))
                if r:
                    return os.read(fd, min(n, 1 << 20))
        return read

    def call(self, msg: dict, arrays: dict | None = None, timeout: float = 60.0,
             cpu_limit: float | None = None):
        start = time.monotonic()
        self.cpu_exceeded = False
        end = start + timeout
        if _DEADLINE is not None:
            if start >= _DEADLINE:
                self.kill()
                raise DeadlineExceeded(f"evaluation deadline passed before {msg.get('cmd')}")
            end = min(end, _DEADLINE)
        try:
            self._write_with_deadline(encode(msg, arrays), end)
            reply, out = decode_stream(self._read_with_deadline(end, cpu_limit))
        except TimeoutError:
            self.kill()
            if _DEADLINE is not None and time.monotonic() >= _DEADLINE:
                raise DeadlineExceeded(f"evaluation deadline passed during {msg.get('cmd')}")
            if self.cpu_exceeded:
                raise SandboxError(f"CPU limit {cpu_limit:.0f}s exceeded on {msg.get('cmd')}")
            raise SandboxError(f"timeout after {timeout:.0f}s on {msg.get('cmd')}")
        except (BrokenPipeError, ProtocolError, OSError) as e:
            self.kill()
            raise SandboxError(f"child died on {msg.get('cmd')}: {e}; stderr: {self.stderr_tail()}")
        reply["wall"] = time.monotonic() - start
        return reply, out

    def peak_rss_mb(self) -> float:
        """Peak memory of the whole sandbox (all its processes, incl. tmpfs)."""
        try:
            return int(_cg_read(os.path.join(_cg("memory", self.name), "memory.max_usage_in_bytes"))) / 2**20
        except (OSError, ValueError):
            raise SandboxError("memory accounting unavailable")

    def mem_now_mb(self) -> float:
        try:
            return int(_cg_read(os.path.join(_cg("memory", self.name), "memory.usage_in_bytes"))) / 2**20
        except (OSError, ValueError):
            raise SandboxError("memory accounting unavailable")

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
        """CPU time of every process the sandbox ever ran (cgroup cpuacct)."""
        try:
            return int(_cg_read(os.path.join(_cg("cpuacct", self.name), "cpuacct.usage"))) / 1e9
        except (OSError, ValueError):
            raise SandboxError("cpu accounting unavailable")

    def reset_peak(self):
        """Reset the cgroup's peak so the next peak reflects only the next call."""
        _cg_write(os.path.join(_cg("memory", self.name), "memory.max_usage_in_bytes"), 0)

    def kill(self):
        _kill_cgroup_tasks(self.name)
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass

    def close(self):
        _LIVE.discard(self)
        try:
            self.kill()
        finally:
            for fh in (self.proc.stdin, self.proc.stdout, self._stderr):
                try:
                    fh.close()
                except Exception:
                    pass
            _kill_cgroup(self.name)
            shutil.rmtree(self.workdir, ignore_errors=True)
            try:
                os.rmdir(self.newroot)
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


def train_arrays(g: dict, rng=None) -> tuple[dict, dict]:
    """Inductive temporal protocol (Paper 1): the training graph holds only
    transactions before t=0.6 (all labelled); the validation graph holds
    transactions before t=0.8 with labels and a mask for the val period.
    Test-period transactions are never sent. With rng, node ids (shared by
    both graphs) and each graph's edge order are randomly permuted, so the
    training graph's ids say nothing about later queries (round 2, V-5)."""
    n = int(g["num_nodes"])
    nperm = rng.permutation(n) if rng is not None else np.arange(n)
    tr = np.flatnonzero(g["mask_train"])
    va = np.flatnonzero(g["mask_train"] | g["mask_val"])
    if rng is not None:
        tr, va = tr[rng.permutation(len(tr))], va[rng.permutation(len(va))]
    arrays = {
        "tr_edge_index": nperm[g["edge_index"][:, tr]].astype(np.int64),
        "tr_edge_attr": g["edge_attr"][tr].astype(np.float32),
        "tr_y": g["y"][tr].astype(np.int64),
        "va_edge_index": nperm[g["edge_index"][:, va]].astype(np.int64),
        "va_edge_attr": g["edge_attr"][va].astype(np.float32),
        "va_y": g["y"][va].astype(np.int64),
        "va_mask": g["mask_val"][va].astype(bool),
    }
    return {"num_nodes": int(g["num_nodes"])}, arrays
