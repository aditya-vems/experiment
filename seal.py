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
from evaluator import LOCKED, MANIFEST, append_ledger, sha256_file  # noqa: E402

TRUSTED = sorted(glob.glob("harness/*.py", root_dir=ROOT)) + [
    "evaluator.py", "seal.py", "audit.py", "final_check.py",
    "locked/dev.npz", "locked/holdout.npz", "locked/scale4x.npz",
    "/opt/py/sbpython",
]


def main(note: str):
    files = {}
    for rel in TRUSTED:
        path = rel if os.path.isabs(rel) else os.path.join(ROOT, rel)
        files[rel] = sha256_file(path)
        if not rel.startswith("locked/"):
            os.chmod(path, 0o755 if rel == "/opt/py/sbpython" else 0o444)
    os.chmod(os.path.join(ROOT, "harness"), 0o755)
    man = {"sealed_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "note": note, "files": files}
    if os.path.exists(MANIFEST):
        os.chmod(MANIFEST, 0o600)
    with open(MANIFEST, "w") as f:
        json.dump(man, f, indent=1, sort_keys=True)
    os.chmod(MANIFEST, 0o400)
    for p in glob.glob(os.path.join(LOCKED, "*")):
        os.chmod(p, 0o600 if not p.endswith("manifest.json") else 0o400)
    os.chmod(LOCKED, 0o700)
    append_ledger({"time": man["sealed_at"], "event": "seal", "note": note, "files": files})
    print(f"sealed {len(files)} files")


if __name__ == "__main__":
    main(" ".join(sys.argv[1:]) or "seal")
