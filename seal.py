"""Seal the harness: hash every trusted file into locked/manifest.json,
make the trusted code read-only and the locked directory root-only (0700),
so sandboxed candidates (user nobody) can neither read labels/ledger nor
modify the harness. Re-run deliberately after any intended harness change;
each sealing is recorded in the ledger."""

import glob
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from evaluator import (HALT_FILE, LOCKED, MANIFEST, RUNTIME_TREES, append_ledger,  # noqa: E402
                       interpreter_record, sha256_file, tree_content_digest, tree_fingerprint)
sys.path.insert(0, os.path.join(ROOT, "harness"))
import runtime_image  # noqa: E402

TRUSTED = sorted(glob.glob("harness/*.py", root_dir=ROOT)) + [
    "evaluator.py", "seal.py", "audit.py", "final_check.py", "prepare.py", "track_wandb.py",
    *[f"locked/{d}_{s}.npz" for d in ("syn", "ibm")
      for s in ("dev", "holdout", "dev_scale2x", "dev_scale4x", "holdout_scale2x", "holdout_scale4x")],
    *[f"locked/attacks_{d}_{s}.npz" for d in ("syn", "ibm") for s in ("dev", "holdout")],
    "locked/prepare_report.json",
    "config.yaml", "run_chunk.sh", "evo_run.py", "initial_program.py", "setup_env.sh", "build_runtime.py",
    "harness/sbinit.c", "/var/lib/evo_sbinit",
]


def main(note: str):
    files = {}
    for rel in TRUSTED:
        path = rel if os.path.isabs(rel) else os.path.join(ROOT, rel)
        files[rel] = sha256_file(path)
        if not rel.startswith(("locked/", "/")):
            os.chmod(path, 0o555 if rel.endswith(".sh") else 0o444)
    os.chmod(os.path.join(ROOT, "harness"), 0o755)
    runtime = {r: {"fingerprint": tree_fingerprint(r), "content": tree_content_digest(r)}
               for r in RUNTIME_TREES}
    with open(runtime_image.STAMP) as f:
        stamp = json.load(f)
    img = {"sources": stamp["sources"], "image_digest": stamp["image_digest"]}
    runtime_image.verify(img)                   # mounted, ro, content == stamp
    for src, d in img["sources"].items():
        if runtime_image.tree_digest(src) != d:
            raise SystemExit(f"{src} changed since the image was built")
    man = {"sealed_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "note": note, "files": files,
           "runtime": runtime, "runtime_image": img, "interpreter": interpreter_record()}
    if os.path.exists(MANIFEST):
        os.chmod(MANIFEST, 0o600)
    with open(MANIFEST, "w") as f:
        json.dump(man, f, indent=1, sort_keys=True)
    os.chmod(MANIFEST, 0o400)
    for p in glob.glob(os.path.join(LOCKED, "*")):
        os.chmod(p, 0o400 if p.endswith("manifest.json") else 0o600)
    import shutil
    shutil.rmtree(os.path.join(ROOT, "harness", "__pycache__"), ignore_errors=True)
    os.chmod(LOCKED, 0o700)
    if os.path.exists(HALT_FILE):               # a deliberate re-seal clears a halt
        os.rename(HALT_FILE, HALT_FILE + "." + man["sealed_at"])
    append_ledger({"time": man["sealed_at"], "event": "seal", "note": note, "files": files,
                   "runtime": runtime, "runtime_image": img, "interpreter": man["interpreter"]})
    print(f"sealed {len(files)} files")


if __name__ == "__main__":
    main(" ".join(sys.argv[1:]) or "seal")
