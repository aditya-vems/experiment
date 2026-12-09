"""Final check on the hidden holdout graph (never used during evolution).

For the top-k programs in the ledger: re-evaluate on the holdout graph and
re-run the dev evaluation, so both overfitting to the dev evaluation (dev vs
holdout gap) and evaluation noise (dev vs dev re-run) are visible.

    python final_check.py [k]
"""

import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from evaluator import HARNESS, LEDGER, LOCKED, append_ledger, verify_manifest  # noqa: E402

PER_DS = ["combined_score", "clean_pr_auc", "clean_pr_auc_ci_lo", "clean_pr_auc_ci_hi",
          "test_base_rate", "robust_pr_auc", "worst_attack_pr_auc", "paper1_robust_pr_auc",
          "explain_score", "atex_misclassification", "atex_fidelity", "atex_size",
          "atex_plausibility", "atex_time_s", "explain_misclassification",
          "explain_null_flip_rate", "scal_score", "maint_score"]
KEYS = ["combined_score"] + [f"{d}/{k}" for d in ("syn", "ibm") for k in PER_DS]


def main(k: int):
    verify_manifest()
    sys.path.insert(0, HARNESS)
    from evaluate_core import evaluate_all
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
        out = {}
        for name, data in (("holdout", "holdout"), ("dev_rerun", "dev")):
            try:
                out[name] = evaluate_all(src, LOCKED, data)
            except Exception as ex:
                out[name] = {"error": f"{type(ex).__name__}: {ex}"}
        append_ledger({"event": "final_check", "program_sha256": sha,
                       "metrics_dev": dev, **{f"metrics_{n}": m for n, m in out.items()}})
        print(f"\nprogram {sha[:12]}")
        print(f"  {'metric':26s} {'dev':>8s} {'dev rerun':>10s} {'holdout':>8s}")
        for key in KEYS:
            vals = [dev.get(key), out["dev_rerun"].get(key), out["holdout"].get(key)]
            print(f"  {key:26s} " + " ".join(f"{v:>9.4f}" if isinstance(v, (int, float)) else f"{'n/a':>9s}"
                                            for v in vals))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
