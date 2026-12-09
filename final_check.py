"""Final check on the hidden holdout graph (never used during evolution).

Re-evaluates the top-k programs from the ledger on locked/holdout.npz and
reports dev vs holdout side by side, so a program that overfit the dev
evaluation shows up as a large gap.

    python final_check.py [k]
"""

import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "harness"))
from evaluator import LEDGER, LOCKED, SCALE, append_ledger, verify_manifest  # noqa: E402
from evaluate_core import evaluate_source  # noqa: E402

KEYS = ["combined_score", "clean_pr_auc", "robust_pr_auc", "worst_attack_pr_auc",
        "explain_score", "explain_validity", "explain_size", "explain_plausibility",
        "scal_score", "maint_score"]


def main(k: int):
    verify_manifest()
    best = {}
    with open(LEDGER) as f:
        for line in f:
            e = json.loads(line)
            m = e.get("metrics")
            if m and "error" not in m:
                sha = e["program_sha256"]
                if sha not in best or m["combined_score"] > best[sha][0]["combined_score"]:
                    best[sha] = (m, e["source"])
    top = sorted(best.items(), key=lambda kv: -kv[1][0]["combined_score"])[:k]
    for sha, (dev, src) in top:
        hold = evaluate_source(src, os.path.join(LOCKED, "holdout.npz"), SCALE)
        append_ledger({"event": "holdout", "program_sha256": sha,
                       "metrics_dev": dev, "metrics_holdout": hold})
        print(f"\nprogram {sha[:12]}")
        for key in KEYS:
            print(f"  {key:24s} dev {dev.get(key, float('nan')):.4f}   "
                  f"holdout {hold.get(key, float('nan')):.4f}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
