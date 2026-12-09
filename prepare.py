"""One-time data preparation (run before seal.py; never during evolution).

  1. generate dev / holdout / scale graphs
  2. leak test: refuse if any trivial label-free rule reaches AP > 3x base rate
  3. train a fixed reference surrogate per dataset
  4. precompute transfer-attack graphs (3 seeds per attack) into locked/
"""

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "harness"))
import attacks as atk  # noqa: E402
from data_gen import generate, leak_report, split_masks  # noqa: E402
from metrics import pr_auc  # noqa: E402
from reference_model import train_reference  # noqa: E402

LOCKED = os.path.join(ROOT, "locked")
SETS = {"dev": (10000, 1001), "holdout": (10000, 2002),
        "scale2x": (20000, 3003), "scale4x": (40000, 4004)}
ATTACK_SEEDS = (11, 12, 13)
LEAK_FACTOR = 3.0


def save_graph(name, g):
    m = split_masks(g["edge_attr"][:, 1])
    np.savez_compressed(os.path.join(LOCKED, f"{name}.npz"), **g,
                        **{f"mask_{k}": v for k, v in m.items()})
    g.update({f"mask_{k}": v for k, v in m.items()})
    return g


def main():
    os.makedirs(LOCKED, exist_ok=True)
    report = {}
    graphs = {}
    for name, (n, seed) in SETS.items():
        g = save_graph(name, generate(n, seed))
        graphs[name] = g
        lr = leak_report(g)
        worst = max(v for k, v in lr.items() if k != "base_rate")
        report[name] = {"edges": int(g["edge_index"].shape[1]), "leak": lr,
                        "test_pos": int(g["y"][g["mask_test"]].sum()),
                        "test_patterns": int(len(np.unique(g["pattern_id"][g["mask_test"] & (g["y"] == 1)])))}
        if worst > LEAK_FACTOR * lr["base_rate"]:
            raise SystemExit(f"LEAK TEST FAILED on {name}: {lr}")
        print(name, report[name]["edges"], "edges; leak test passed (worst rule AP "
              f"{worst:.3f} vs base {lr['base_rate']:.3f})", flush=True)

    for name in ("dev", "holdout"):
        g = graphs[name]
        surrogate, val_ap = train_reference(g)
        yt = g["y"][g["mask_test"]]
        clean = pr_auc(yt, surrogate(g)[g["mask_test"]])
        report[name]["surrogate"] = {"val_ap": val_ap, "test_ap": clean}
        print(f"{name}: surrogate val AP {val_ap:.3f} test AP {clean:.3f}", flush=True)
        out = {}
        for aname, fn in atk.PRECOMPUTED.items():
            vals = []
            for seed in ATTACK_SEEDS:
                h, ia, ib = fn(g, np.random.default_rng(seed), surrogate)
                p = surrogate(h)
                score = 0.5 * (p[ia] + p[ib])
                vals.append(pr_auc(yt, score[g["mask_test"]]))
                key = f"{aname}__{seed}__"
                out[key + "edge_index"] = h["edge_index"]
                out[key + "edge_attr"] = h["edge_attr"]
                out[key + "num_nodes"] = np.int64(h["num_nodes"])
                out[key + "idx_a"] = ia
                out[key + "idx_b"] = ib
            report[name].setdefault("surrogate_attacks", {})[aname] = float(np.mean(vals))
            print(f"  {aname}: surrogate PR-AUC {np.mean(vals):.3f}", flush=True)
        np.savez_compressed(os.path.join(LOCKED, f"attacks_{name}.npz"), **out)
    with open(os.path.join(LOCKED, "prepare_report.json"), "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
