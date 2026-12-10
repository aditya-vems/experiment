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
sys.argv = ["/rt/harness/runner.py"] + sys.argv[1:]
runpy.run_path("/rt/harness/runner.py", run_name="__main__")
