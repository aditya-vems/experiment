"""Build the sandbox runtime (harness v3), run as root before seal.py and
after every container restart (the image lives in tmpfs).

  1. compile harness/sbinit.c statically -> /var/lib/evo_sbinit (root-only)
  2. build the read-only tmpfs image /var/lib/evo_runtime from the CPU-only
     interpreter + site-packages and the sandbox-side harness files
If locked/manifest.json exists, the source trees must match their sealed
digests and the new image must reproduce the sealed image digest; otherwise
the run stays halted until a deliberate re-seal."""

import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "harness"))
import runtime_image as ri  # noqa: E402

SBINIT = "/var/lib/evo_sbinit"


def main():
    subprocess.run(["gcc", "-O2", "-static", "-Wall", "-Werror", "-o", SBINIT,
                    os.path.join(ROOT, "harness", "sbinit.c")], check=True)
    os.chmod(SBINIT, 0o700)
    sources = {ri.PY_SRC: ri.tree_digest(ri.PY_SRC), ri.SITE_SRC: ri.tree_digest(ri.SITE_SRC)}
    man_path = os.path.join(ROOT, "locked", "manifest.json")
    sealed = None
    if os.path.exists(man_path):
        sealed = json.load(open(man_path)).get("runtime_image")
        if sealed and sealed["sources"] != sources:
            sys.exit("source trees differ from the sealed ones; refusing to build")
    stamp = ri.build(sources, SBINIT)
    print("image digest", stamp["image_digest"])
    if sealed and sealed["image_digest"] != stamp["image_digest"]:
        sys.exit("rebuilt image differs from the sealed image digest: re-seal deliberately")


if __name__ == "__main__":
    main()
