"""Audit: verify the ledger hash chain, the current manifest, and re-check
that every program's recorded hash matches its recorded source.

    python audit.py            -> exits non-zero on any inconsistency
"""

import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from evaluator import LEDGER, verify_manifest  # noqa: E402


def main():
    ok = True
    prev = "0" * 64
    n = evals = 0
    with open(LEDGER) as f:
        for i, line in enumerate(f, 1):
            e = json.loads(line)
            h = e.pop("entry_hash")
            if e["prev_hash"] != prev:
                print(f"line {i}: broken chain"); ok = False
            # entry_hash = sha256(prev_hash + entry-without-entry_hash)
            body = json.dumps(e, sort_keys=True)
            if hashlib.sha256((prev + body).encode()).hexdigest() != h:
                print(f"line {i}: entry hash mismatch"); ok = False
            if "source" in e and hashlib.sha256(e["source"].encode()).hexdigest() != e["program_sha256"]:
                print(f"line {i}: program hash mismatch"); ok = False
            prev = h
            n += 1
            evals += "metrics" in e
    try:
        verify_manifest()
        print("manifest: OK")
    except Exception as ex:
        print(f"manifest: {ex}"); ok = False
    print(f"ledger: {n} entries ({evals} evaluations), chain {'OK' if ok else 'BROKEN'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
