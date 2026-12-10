"""Final check on the hidden holdout graphs (never used during evolution).

Selects the top-k programs from ledger evaluations made with the CURRENT
sealed manifest (round 2, D-10), plus the unevolved baseline, and evaluates
each on dev and holdout, on both benchmarks, over several harness-chosen
training seeds (round 2, C-H2: training-seed noise dominates single runs).
Reports mean and SD over seeds, and the paired difference to the baseline
on the same seeds with a 95% t-interval. No improvement is claimed unless
that interval excludes 0.

    python final_check.py [k] [--seeds 101,102,103,104,105] [--targets 128]
"""

import argparse
import hashlib
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from evaluator import HARNESS, LEDGER, LOCKED, append_ledger, verify_manifest  # noqa: E402

PER_DS = ["combined_score", "clean_pr_auc", "clean_pr_auc_ci_lo", "clean_pr_auc_ci_hi",
          "clean_roc_auc", "test_base_rate", "robust_pr_auc", "worst_attack_pr_auc",
          "transfer_rewire_pr_auc", "robust_rel_drop", "explain_score",
          "atex_misclassification", "atex_misclassification_unfiltered", "atex_fidelity",
          "atex_fidelity_valid", "atex_fidelity_calibrated", "atex_size",
          "atex_plausibility", "atex_time_s", "atex_n_success", "atex_misclassification_incl_recipe",
          "explain_recipe_rate",
          "explain_null_flip_rate", "explain_balance_violation", "scal_score",
          "scal_time_exponent", "scal_mem_exponent", "maint_score", "ece"]
T975 = {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57, 7: 2.45, 8: 2.36, 9: 2.31, 10: 2.26}


def ci(diffs):
    d = np.asarray([x for x in diffs if x is not None and math.isfinite(x)], float)
    if len(d) < 2:
        return float("nan"), float("nan"), float("nan")
    m, se = float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))
    t = T975.get(len(d), 2.0)
    return m, m - t * se, m + t * se


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("k", nargs="?", type=int, default=3)
    ap.add_argument("--seeds", default="101,102,103,104,105")
    ap.add_argument("--targets", type=int, default=128)
    ap.add_argument("--splits", default="dev,holdout")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    man = verify_manifest()
    sys.path.insert(0, HARNESS)
    from evaluate_core import DATASETS, evaluate_all
    best = {}
    with open(LEDGER) as f:
        for line in f:
            e = json.loads(line)
            m = e.get("metrics")
            if not m or "error" in m or e.get("manifest_sha256") != man or "source" not in e:
                continue
            sha = e["program_sha256"]
            if sha not in best or m["combined_score"] > best[sha][0]["combined_score"]:
                best[sha] = (m, e["source"])
    top = sorted(best.items(), key=lambda kv: -kv[1][0]["combined_score"])[:args.k]
    base_src = open(os.path.join(ROOT, "initial_program.py")).read()
    base_sha = hashlib.sha256(base_src.encode()).hexdigest()
    progs = [(base_sha, base_src, "baseline")] + [(s, v[1], "evolved") for s, v in top if s != base_sha]
    # round 3: resumable (container restarts, job limits). A (program, split,
    # seed, targets) result already in the ledger under the CURRENT manifest
    # is reused, never recomputed or replaced
    done = {}
    with open(LEDGER) as f:
        for line in f:
            e = json.loads(line)
            # failed evaluations are NOT reused: they are retried (verification N7)
            if e.get("event") == "final_check" and e.get("manifest_sha256") == man \
                    and not (e.get("metrics") or {}).get("error"):
                done[(e["program_sha256"], e["split"], e["seed"], e.get("n_targets"))] = e["metrics"]
    results = {}
    for sha, src, kind in progs:
        for split in args.splits.split(","):
            for seed in seeds:
                key = (sha, split, seed, args.targets)
                if key in done:
                    results[(sha, split, seed)] = r = done[key]
                    print(f"{kind} {sha[:10]} {split} seed {seed}: (from ledger) combined "
                          f"{r.get('combined_score')}", flush=True)
                    continue
                r = evaluate_all(src, LOCKED, split, datasets=DATASETS, seed=seed, n_targets=args.targets)
                results[(sha, split, seed)] = r
                append_ledger({"event": "final_check", "program_sha256": sha, "kind": kind,
                               "split": split, "seed": seed, "n_targets": args.targets,
                               "manifest_sha256": man, "metrics": r})
                print(f"{kind} {sha[:10]} {split} seed {seed}: combined {r.get('combined_score')}",
                      flush=True)
    print("\nScope of the intervals (round 3, C3-8): the paired 95% t-interval varies the\n"
          "training seed, the value jitter and (seeded) explanation targets / null edits /\n"
          "attack probes; the test transactions are fixed per split. PRIMARY endpoint\n"
          "(pre-registered): holdout ibm/combined_score paired difference vs baseline.\n"
          "Every other line is descriptive: about 100 intervals per program, no multiplicity\n"
          "correction, so a single 'significant' secondary interval is not evidence.")
    failed = {(sha, sp, sd) for (sha, sp, sd), r in results.items() if r.get("error")}
    for key in sorted(failed):
        print("FAILED evaluation:", key[0][:12], key[1], "seed", key[2], str(results[key].get("error"))[:120])
    for sha, src, kind in progs:
        print(f"\n=== {kind} {sha[:12]}  (mean +- SD over seeds {seeds}; paired diff vs baseline, 95% CI)")
        for split in args.splits.split(","):
            print(f"  -- {split}")
            for ds in DATASETS:
                for key in PER_DS:
                    k = f"{ds}/{key}"
                    v = [results[(sha, split, s)].get(k) for s in seeds]
                    v = [x for x in v if isinstance(x, (int, float)) and math.isfinite(x)]
                    if not v:
                        continue
                    # round 3 (C3-8): n = seeds with a finite value; failed
                    # seeds are counted, never silently dropped
                    line = (f"  {k:36s} {np.mean(v):9.4f} +- {np.std(v, ddof=1) if len(v) > 1 else 0:7.4f}"
                            f"  n={len(v)}/{len(seeds)}")
                    if kind != "baseline":
                        diffs = []
                        for s in seeds:
                            a, b = results[(sha, split, s)].get(k), results[(base_sha, split, s)].get(k)
                            ok = all(isinstance(x, (int, float)) and math.isfinite(x) for x in (a, b))
                            diffs.append(a - b if ok else None)
                        m, lo, hi = ci(diffs)
                        line += f"   diff {m:+.4f} [{lo:+.4f}, {hi:+.4f}]"
                    print(line)


if __name__ == "__main__":
    main()
