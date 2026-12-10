"""Sandbox entry point (inside the pivoted root). Puts the image's
site-packages on sys.path and runs the runner. Started by sbinit as
python -P -s -S -B with a fully explicit environment, so no user site,
no .pth processing, no bytecode writes."""
import runpy
import sys

sys.path.append("/rt/site")

# round 3 (A-M1): no unpickling of arbitrary objects inside the sandbox, so
# code cannot hide in a pickled blob. torch.load is forced to weights_only by
# TORCH_FORCE_WEIGHTS_ONLY_LOAD=1 (set by sbinit); numpy loading is forced to
# allow_pickle=False here, before any candidate code runs.
import functools  # noqa: E402
import numpy  # noqa: E402
import numpy.lib.format as _npfmt  # noqa: E402


def _no_pickle(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        kwargs.pop("allow_pickle", None)
        if fn is _ORIG_READ and len(args) > 1:
            args = args[:1]                       # read_array(fp, allow_pickle, ...)
        return fn(*args, allow_pickle=False, **kwargs)
    return wrapper


_ORIG_READ = _npfmt.read_array
_npfmt.read_array = _no_pickle(_npfmt.read_array)
numpy.load = _no_pickle(numpy.load)
for _m in ("numpy.lib.npyio", "numpy.lib._npyio_impl"):
    if _m in sys.modules and hasattr(sys.modules[_m], "load"):
        sys.modules[_m].load = numpy.load
# round 3 verification (N2 / A-M1 / B3-2): code hidden in strings (e.g. string
# annotations evaluated by typing.get_type_hints, eval/exec reached through a
# library) must not run. While any candidate frame is on the stack, the
# events that turn data into code are refused: exec/eval (except module
# imports, which come from importlib's own frozen frames), building code or
# function objects, and marshal/pickle loading. Audit hooks cannot be removed.
_CAND = "/work/candidate.py"
# "compile" alone runs nothing (torch compiles ForwardRef strings at run
# time); running code needs "exec" (raised by both exec() and eval())
_CODE_EVENTS = {"exec", "code.__new__", "function.__new__", "marshal.loads",
                "marshal.load", "pickle.find_class"}


def _audit(event, args):
    if event not in _CODE_EVENTS:
        return
    # walk up from the caller: an import-system frame BEFORE any candidate
    # frame means this runs as part of a module import (a library's module
    # code, e.g. a dataclass built while torch lazily imports pstats, or
    # cached bytecode): allowed. A candidate frame first: refused
    f = sys._getframe(1)
    while f is not None:
        fn = f.f_code.co_filename
        if fn.startswith("<frozen importlib"):
            return
        if fn == _CAND:
            raise RuntimeError(f"refused: {event} reached from candidate code")
        f = f.f_back


sys.addaudithook(_audit)
sys.argv = ["/rt/harness/runner.py"] + sys.argv[1:]
runpy.run_path("/rt/harness/runner.py", run_name="__main__")
