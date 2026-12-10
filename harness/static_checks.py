"""Static policy + maintainability metrics for candidate source.

The OS sandbox is the real guarantee; this is defence in depth and keeps
evolved code honest and readable: no file, process, network, reflection
or dynamic-code access, only numerical libraries.
"""

from __future__ import annotations

import ast

from radon.complexity import cc_visit
from radon.metrics import mi_visit
from radon.raw import analyze

ALLOWED_IMPORTS = {"torch", "numpy", "math", "typing", "dataclasses", "collections",
                   "functools", "itertools", "heapq", "time", "io", "__future__"}
BANNED_NAMES = {"eval", "exec", "compile", "__import__", "open", "globals", "locals",
                "vars", "getattr", "setattr", "delattr", "breakpoint", "input", "memoryview"}
BANNED_ATTRS = {"__dict__", "__class__", "__globals__", "__code__", "__subclasses__",
                "__builtins__", "__getattribute__", "__reduce__", "__reduce_ex__",
                "__setstate__", "system", "popen", "load_library", "_C", "os", "sys",
                "open", "FileIO", "fork", "hub", "cpp_extension", "ctypes", "library",
                "share_memory_", "from_file", "subprocess", "importlib"}
REQUIRED_FUNCS = ("build_and_train", "load", "predict", "explain")
# Round 2 (A4): `from torch.serialization import os` passed the old check.
# A from-import must name an allowed MODULE exactly, and no imported name may
# be banned, private or '*'. (The OS sandbox remains the real guarantee.)
ALLOWED_FROM_MODULES = {"__future__", "typing", "dataclasses", "collections", "functools",
                        "itertools", "heapq", "math", "time", "torch", "torch.nn",
                        "torch.nn.functional", "torch.optim", "torch.optim.lr_scheduler",
                        "numpy"}


def policy_violations(src: str) -> list[str]:
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return [f"syntax error: {e}"]
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in ALLOWED_IMPORTS:
                    bad.append(f"import {a.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.level or (node.module or "") not in ALLOWED_FROM_MODULES:
                bad.append(f"from {node.module} import")
            for a in node.names:
                if (a.name == "*" or a.name.startswith("_") and node.module != "__future__"
                        or a.name in BANNED_NAMES or a.name in BANNED_ATTRS):
                    bad.append(f"from {node.module} import {a.name}")
        elif isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            bad.append(f"name {node.id}")
        elif isinstance(node, ast.Attribute) and node.attr in BANNED_ATTRS:
            bad.append(f"attribute .{node.attr}")
    top = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    bad += [f"missing function {f}" for f in REQUIRED_FUNCS if f not in top]
    return bad


def canonical_source(src: str) -> str:
    """Source without comments and docstrings, in canonical layout
    (ast.unparse): maintainability cannot be raised by adding text or by
    reformatting (round 2, D-12)."""
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None),
                                                                     ast.Constant) \
                    and isinstance(body[0].value.value, str):
                node.body = body[1:] or [ast.Pass()]
    return ast.unparse(tree)


def maintainability(src: str) -> dict:
    src = canonical_source(src)
    raw = analyze(src)
    blocks = cc_visit(src)
    ccs = [b.complexity for b in blocks] or [1]
    mi = float(mi_visit(src, multi=False))
    loc = int(raw.sloc)
    max_cc = int(max(ccs))
    score = (0.4 * min(1.0, mi / 100.0)
             + 0.3 * min(1.0, max(0.0, (20 - max_cc) / 15))
             + 0.3 * min(1.0, max(0.0, (500 - loc) / 350)))
    return {"loc": loc, "max_cc": max_cc, "mean_cc": float(sum(ccs) / len(ccs)),
            "mi": mi, "maint_score": float(score)}
