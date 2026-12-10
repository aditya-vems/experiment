"""Sandbox entry point (inside the pivoted root). Puts the image's
site-packages on sys.path and runs the runner. Started by sbinit as
python -I -S -B, so no user site, no .pth processing, no bytecode writes."""
import runpy
import sys

sys.path.append("/rt/site")
sys.argv = ["/rt/harness/runner.py"] + sys.argv[1:]
runpy.run_path("/rt/harness/runner.py", run_name="__main__")
