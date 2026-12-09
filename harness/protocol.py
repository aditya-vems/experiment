"""Safe framed IPC between the evaluator (root) and a sandboxed candidate.

Never uses pickle: a frame is a JSON header plus raw numpy buffers whose
dtypes are restricted to a fixed allow-list, so a malicious candidate can
send nothing that executes code in the evaluator process.

Frame layout: 8-byte big-endian header length | header JSON |
              concatenated raw array bytes.
Header: {"msg": {...json...}, "arrays": [[name, dtype, shape], ...]}
"""

from __future__ import annotations

import json
import struct

import numpy as np

ALLOWED_DTYPES = {"float32", "float64", "int64", "int32", "uint8", "bool"}
MAX_FRAME_BYTES = 512 * 1024 * 1024
MAX_HEADER_BYTES = 4 * 1024 * 1024


class ProtocolError(RuntimeError):
    pass


def encode(msg: dict, arrays: dict | None = None) -> bytes:
    arrays = arrays or {}
    meta, blobs = [], []
    for name, arr in arrays.items():
        arr = np.ascontiguousarray(arr)
        if arr.dtype.name not in ALLOWED_DTYPES:
            raise ProtocolError(f"dtype {arr.dtype} not allowed for {name}")
        meta.append([name, arr.dtype.name, list(arr.shape)])
        blobs.append(arr.tobytes())
    header = json.dumps({"msg": msg, "arrays": meta}).encode()
    return struct.pack(">Q", len(header)) + header + b"".join(blobs)


def read_exact(read, n: int) -> bytes:
    chunks, got = [], 0
    while got < n:
        b = read(n - got)
        if not b:
            raise ProtocolError("stream closed")
        chunks.append(b)
        got += len(b)
    return b"".join(chunks)


def decode_stream(read) -> tuple[dict, dict]:
    (hlen,) = struct.unpack(">Q", read_exact(read, 8))
    if hlen > MAX_HEADER_BYTES:
        raise ProtocolError("header too large")
    header = json.loads(read_exact(read, hlen))
    if not isinstance(header, dict) or set(header) != {"msg", "arrays"}:
        raise ProtocolError("malformed header")
    arrays, total = {}, 0
    for item in header["arrays"]:
        name, dtype, shape = item
        if dtype not in ALLOWED_DTYPES or not isinstance(name, str):
            raise ProtocolError(f"bad array spec {item!r}")
        shape = tuple(int(s) for s in shape)
        if any(s < 0 for s in shape):
            raise ProtocolError("negative shape")
        nbytes = int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize
        total += nbytes
        if total > MAX_FRAME_BYTES:
            raise ProtocolError("frame too large")
        arrays[name] = np.frombuffer(read_exact(read, nbytes), dtype=dtype).reshape(shape)
    if not isinstance(header["msg"], dict):
        raise ProtocolError("msg must be an object")
    return header["msg"], arrays
