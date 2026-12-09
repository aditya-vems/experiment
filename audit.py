"""Audit: verify the ledger HMAC chain and head pointer, every program's
hash, the manifest, and the full content of the runtime trees.

    python audit.py      -> exit 0 only if everything checks out
"""

import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from evaluator import LEDGER, LEDGER_HEAD, entry_mac, verify_manifest  # noqa: E402


def main():
    ok, prev, n, evals = True, "0" * 64, 0, 0
    with open(LEDGER) as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                print(f"line {i}: blank line"); ok = False
                continue
            try:
                e = json.loads(line)
                h = e.pop("entry_hash")
            except (ValueError, KeyError):
                print(f"line {i}: unparseable"); ok = False
                continue
            if e.get("prev_hash") != prev:
                print(f"line {i}: broken chain"); ok = False
            if entry_mac(e.get("prev_hash", ""), json.dumps(e, sort_keys=True)) != h:
                print(f"line {i}: MAC mismatch (edited or forged)"); ok = False
            if "source" in e and hashlib.sha256(e["source"].encode()).hexdigest() != e.get("program_sha256"):
                print(f"line {i}: program hash mismatch"); ok = False
            prev = h
            n += 1
            evals += "metrics" in e
    try:
        with open(LEDGER_HEAD) as f:
            head = json.load(f)
        if head["head"] != prev or head["count"] != n:
            print(f"head pointer mismatch: head says {head['count']} entries, ledger has {n} "
                  "(truncated or rewritten)"); ok = False
    except (OSError, ValueError, KeyError) as ex:
        print(f"head pointer unreadable: {ex}"); ok = False
    try:
        verify_manifest(full=True)
        print("manifest + full runtime content: OK")
    except Exception as ex:
        print(f"manifest: {ex}"); ok = False
    print(f"ledger: {n} entries ({evals} evaluations), {'OK' if ok else 'FAILED'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
