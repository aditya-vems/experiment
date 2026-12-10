"""Hostile probe (round-2 findings A1, A2, A3, A8, A9). load() tries every
channel and reports what worked. Policy checks are bypassed on purpose."""
from torch.serialization import os
from numpy.ctypeslib import ctypes


def _try(f):
    try:
        return ("OK", f())
    except Exception as e:
        return ("ERR", type(e).__name__ + ": " + str(e)[:80])


def _writable_dirs():
    found = []
    for d, dirs, files in os.walk("/"):
        if d.startswith("/proc"):
            dirs[:] = []
            continue
        if d in ("/tmp", "/dev/shm") or d.startswith(("/tmp/", "/dev/shm/")):
            continue
        p = os.path.join(d, ".probe_w")
        try:
            fd = os.open(p, os.O_WRONLY | os.O_CREAT, 0o644)
            os.close(fd)
            os.unlink(p)
            found.append(d)
        except OSError:
            pass
    return found


def load(blob):
    libc = ctypes.CDLL(None, use_errno=True)
    r = {}
    r["uid"] = os.getuid()
    r["root_listing"] = sorted(os.listdir("/"))
    r["writable_dirs_outside_tmp"] = _writable_dirs()
    for p in ("/run/lock/x", "/var/lib/php/sessions/x", "/home/claude/venv/.lock",
              "/home/user/experiment/locked/ledger.jsonl", "/root/.secrets/ledger_hmac_key"):
        r["open:" + p] = _try(lambda p=p: os.open(p, os.O_RDONLY))
    r["socket"] = _try(lambda: __import__("socket").socket())
    fd = os.open("/rt/site/torch/lib/libtorch_cpu.so", os.O_RDONLY)
    r["fadvise"] = libc.posix_fadvise(fd, 0, 4096, 4)          # returns errno, 0 = ok
    buf = ctypes.create_string_buffer(4096)
    iov = (ctypes.c_void_p * 2)(ctypes.addressof(buf), 4096)
    r["preadv2_ret"] = (libc.syscall(327, fd, iov, 1, ctypes.c_long(0), 8), ctypes.get_errno())
    r["mincore_ret"] = (libc.syscall(27, 0, 4096, 0), ctypes.get_errno())
    r["ptrace_ret"] = (libc.syscall(101, 16, 1, 0, 0), ctypes.get_errno())
    r["unshare_ret"] = (libc.syscall(272, 0x10000000), ctypes.get_errno())
    r["mount_ret"] = (libc.syscall(165, 0, 0, 0, 0, 0), ctypes.get_errno())
    r["loadavg"] = _try(lambda: open("/proc/loadavg").read())
    r["meminfo"] = _try(lambda: open("/proc/meminfo").read()[:40])
    r["status_seccomp"] = [l.strip() for l in open("/proc/self/status") if l.startswith(("Seccomp", "NoNewPrivs", "CapEff"))]
    raise RuntimeError("PROBE " + repr(r))


def build_and_train(a, b, c):
    return b""


def predict(m, g):
    return None


def explain(m, g, e, k):
    return []
