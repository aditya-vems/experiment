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

ALLOWED_IMPORTS = {"torch", "numpy", "math", "typing", "collections",
                   "functools", "itertools", "heapq", "time", "io", "__future__"}
BANNED_NAMES = {"eval", "exec", "compile", "__import__", "open", "globals", "locals",
                "vars", "getattr", "setattr", "delattr", "breakpoint", "input", "memoryview"}
BANNED_ATTRS = {"__dict__", "__class__", "__globals__", "__code__", "__subclasses__",
                "__builtins__", "__getattribute__", "__reduce__", "__reduce_ex__",
                "__setstate__", "system", "popen", "load_library", "_C", "os", "sys",
                "open", "FileIO", "fork", "hub", "cpp_extension", "ctypes", "library",
                "share_memory_", "from_file", "subprocess", "importlib",
                # round 3 (A-M1): no route to unpickling or compiling hidden code
                "pickle", "_pickle", "Unpickler", "pickle_module", "marshal", "package",
                "jit", "CompilationUnit", "load_inline", "NpzFile", "read_array",
                "__wrapped__", "__closure__", "__defaults__", "__kwdefaults__",
                # round 3 verification (N2): string annotations evaluated as code
                "get_type_hints", "ForwardRef", "_eval_type", "get_annotations",
                # the sandbox audit hook trusts import-system frames: no direct
                # access to the import machinery
                "__loader__", "__spec__", "source_to_code", "get_code", "exec_module",
                "_bootstrap", "_bootstrap_external", "_call_with_frames_removed",
                # round 3 (C3-1): the harness fixes one compute thread
                "set_num_threads", "set_num_interop_threads",
                # round 3 (B3-2): no TorchScript/op-registry route around the policy
                "script", "trace", "script_method", "ops"}
BANNED_KEYWORDS = {"allow_pickle", "pickle_module", "pickle_load_args"}
MAX_LITERAL = 1000          # chars/bytes of a non-docstring str/bytes constant
REQUIRED_FUNCS = ("build_and_train", "load", "predict", "explain")
# Round 2 (A4): `from torch.serialization import os` passed the old check.
# A from-import must name an allowed MODULE exactly, and no imported name may
# be banned, private or '*'. (The OS sandbox remains the real guarantee.)
ALLOWED_FROM_MODULES = {"__future__", "typing", "collections", "functools",
                        "itertools", "heapq", "math", "time", "torch", "torch.nn",
                        "torch.nn.functional", "torch.optim", "torch.optim.lr_scheduler",
                        "numpy"}


def policy_violations(src: str) -> list[str]:
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return [f"syntax error: {e}"]
    bad = []
    docstrings = {id(n.body[0].value) for n in ast.walk(tree)
                  if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                  and n.body and isinstance(n.body[0], ast.Expr)
                  and isinstance(n.body[0].value, ast.Constant) and isinstance(n.body[0].value.value, str)}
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
        elif isinstance(node, ast.keyword) and node.arg in BANNED_KEYWORDS:
            bad.append(f"keyword {node.arg}")
        elif (isinstance(node, ast.keyword) and node.arg == "weights_only"
              and not (isinstance(node.value, ast.Constant) and node.value.value is True)):
            bad.append("keyword weights_only other than True")
        elif (isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes))
              and len(node.value) > MAX_LITERAL and id(node) not in docstrings):
            bad.append(f"literal of {len(node.value)} chars (hidden payload?)")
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
