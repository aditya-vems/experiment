"""One-time data preparation (run before seal.py; never during evolution).

Two benchmarks, each with dev / holdout / scale2x / scale4x graphs:
  syn : synthetic generator (harness/data_gen.py)
  ibm : IBM AML HI-Small subgraphs (harness/ibm_data.py, docs/data_ibm.md)

  1. build graphs; temporal split masks are stored in each npz
  2. leak test: refuse if a trivial label-free rule reaches AP > 3x base rate
     (synthetic: every rule. IBM: the timestamp rule only, the one artifact our
     split could introduce; feature rules such as payment format or duplicate
     amounts are properties of the published data and are reported, not
     altered)
  3. train a fixed reference surrogate per dev/holdout graph
  4. precompute transfer-attack graphs (3 seeds per attack) into locked/
"""

import hashlib
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "harness"))
import attacks as atk  # noqa: E402
import ibm_data  # noqa: E402
from data_gen import generate, leak_report, split_masks  # noqa: E402
from metrics import pr_auc  # noqa: E402
from reference_model import train_reference  # noqa: E402

LOCKED = os.path.join(ROOT, "locked")
IBM_DIR = "/root/data/ibm"
IBM_FILES = {"HI-Small_Trans.csv": "b19d39f515523373f991b689c07e11e7b0b95c17a2c27a87d91584ae16c5b040",
             "HI-Small_Patterns.txt": "2c546b5ce6009e73851f0139af053cf845f08bf92f3bc82fe1eb937dec2ef39b"}
SYN_SETS = {"dev": (10000, 1001), "holdout": (10000, 2002),
            "scale2x": (20000, 3003), "scale4x": (40000, 4004)}
# name: (account half, target edges, snowball seed)
IBM_SETS = {"dev": (0, 200_000, 1), "holdout": (1, 200_000, 2),
            "scale2x": (0, 400_000, 3), "scale4x": (0, 800_000, 4)}
ATTACK_SEEDS = (11, 12, 13)
LEAK_FACTOR = 3.0
IBM_STRICT_RULES = ("timestamp",)   # dup_amount is a property of the published data (docs/data_ibm.md)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def save_graph(name, g, masks):
    g.update({f"mask_{k}": v for k, v in masks.items()})
    np.savez_compressed(os.path.join(LOCKED, f"{name}.npz"), **g)
    return g


def leak_check(ds, name, g, report):
    lr = leak_report(g)
    rules = [k for k in lr if k != "base_rate"]
    strict = rules if ds == "syn" else [r for r in rules if r in IBM_STRICT_RULES]
    worst = max(lr[k] for k in strict)
    report.update({"edges": int(g["edge_index"].shape[1]), "nodes": int(g["num_nodes"]),
                   "leak": lr, "leak_strict_rules": strict,
                   "illicit_rate": float(g["y"].mean()),
                   "test_pos": int(g["y"][g["mask_test"]].sum()),
                   "test_patterns": int(len(np.unique(g["pattern_id"][g["mask_test"] & (g["y"] == 1)])))})
    if worst > LEAK_FACTOR * lr["base_rate"]:
        raise SystemExit(f"LEAK TEST FAILED on {ds}_{name}: {lr}")
    print(f"{ds}_{name}: {report['edges']} edges, {report['test_pos']} test positives; leak test "
          f"passed (worst strict rule AP {worst:.4f} vs base {lr['base_rate']:.4f})", flush=True)


def build_syn(graphs, report):
    for name, (n, seed) in SYN_SETS.items():
        g = generate(n, seed)
        g = save_graph(f"syn_{name}", g, split_masks(g["edge_attr"][:, 1]))
        graphs[f"syn_{name}"] = g
        report[f"syn_{name}"] = {}
        leak_check("syn", name, g, report[f"syn_{name}"])


def build_ibm(graphs, report):
    for fn, digest in IBM_FILES.items():
        if sha256(os.path.join(IBM_DIR, fn)) != digest:
            raise SystemExit(f"IBM file {fn} does not match the recorded sha256")
    G = ibm_data.load_full(os.path.join(IBM_DIR, "HI-Small_Trans.csv"),
                           os.path.join(IBM_DIR, "HI-Small_Patterns.txt"))
    report["ibm_full"] = G["stats"]
    half = ibm_data.account_half(G["account_names"])
    adj = ibm_data._neighbours(G)
    for name, (h_id, target, seed) in IBM_SETS.items():
        g = ibm_data.build_subgraph(G, half == h_id, target, seed, adj)
        g = save_graph(f"ibm_{name}", g, ibm_data.split_masks_cut(g["edge_attr"][:, 1], G["cut"]))
        graphs[f"ibm_{name}"] = g
        report[f"ibm_{name}"] = {"account_half": h_id, "snowball_seed": seed}
        leak_check("ibm", name, g, report[f"ibm_{name}"])
    d, h = graphs["ibm_dev"]["source_edge"], graphs["ibm_holdout"]["source_edge"]
    if np.intersect1d(d, h).size:
        raise SystemExit("ibm dev and holdout share transactions")


def precompute_attacks(name, g, report):
    surrogate, val_ap = train_reference(g)
    yt = g["y"][g["mask_test"]]
    clean = pr_auc(yt, surrogate(g)[g["mask_test"]])
    report["surrogate"] = {"val_ap": val_ap, "test_ap": clean}
    print(f"{name}: surrogate val AP {val_ap:.3f} test AP {clean:.3f}", flush=True)
    out = {}
    for aname, fn in atk.PRECOMPUTED.items():
        vals = []
        for seed in ATTACK_SEEDS:
            h, ia, ib = fn(g, np.random.default_rng(seed), surrogate)
            p = surrogate(h)
            vals.append(pr_auc(yt, (0.5 * (p[ia] + p[ib]))[g["mask_test"]]))
            key = f"{aname}__{seed}__"
            out[key + "edge_index"] = h["edge_index"]
            out[key + "edge_attr"] = h["edge_attr"]
            out[key + "num_nodes"] = np.int64(h["num_nodes"])
            out[key + "idx_a"] = ia
            out[key + "idx_b"] = ib
        report.setdefault("surrogate_attacks", {})[aname] = float(np.mean(vals))
        print(f"  {aname}: surrogate PR-AUC {np.mean(vals):.3f}", flush=True)
    np.savez_compressed(os.path.join(LOCKED, f"attacks_{name}.npz"), **out)


def main():
    os.makedirs(LOCKED, exist_ok=True)
    report, graphs = {}, {}
    build_syn(graphs, report)
    build_ibm(graphs, report)
    for name in ("syn_dev", "syn_holdout", "ibm_dev", "ibm_holdout"):
        precompute_attacks(name, graphs[name], report[name])
    with open(os.path.join(LOCKED, "prepare_report.json"), "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
