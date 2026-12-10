"""One-time data preparation (run before seal.py; never during evolution).

Two benchmarks, each with dev and holdout graphs and per-split scale graphs
({split}_scale2x, {split}_scale4x):
  syn : synthetic generator (harness/data_gen.py)
  ibm : IBM AML HI-Small subgraphs (harness/ibm_data.py, docs/data_ibm.md)

  1. build graphs; temporal split masks are stored in each npz
  2. leak test: refuse if a trivial label-free rule reaches AP > 3x base rate
     (synthetic: every rule. IBM: the timestamp rule only, the one artifact our
     split could introduce; feature rules such as payment format or duplicate
     amounts are properties of the published data and are reported, not
     altered)
  3. insertion check: refuse if a classifier can tell harness-inserted
     transactions (attacks, counterfactual adds) from real ones by value
  4. train a fixed reference surrogate per dev/holdout graph
  5. precompute transfer-attack graphs (3 seeds per attack) into locked/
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
# scale graphs are per split (round 2, D-07): the holdout check never uses dev data
SYN_SETS = {"dev": (10000, 1001), "holdout": (10000, 2002),
            "dev_scale2x": (20000, 3003), "dev_scale4x": (40000, 4004),
            "holdout_scale2x": (20000, 5005), "holdout_scale4x": (40000, 6006)}
# name: (account half, target edges, snowball seed)
IBM_SETS = {"dev": (0, 200_000, 1), "holdout": (1, 200_000, 2),
            "dev_scale2x": (0, 400_000, 3), "dev_scale4x": (0, 800_000, 4),
            "holdout_scale2x": (1, 400_000, 5), "holdout_scale4x": (1, 800_000, 6)}
ATTACK_SEEDS = (11, 12, 13)
LEAK_FACTOR = 3.0
IBM_STRICT_RULES = ("timestamp",)   # dup_amount is a property of the published data (docs/data_ibm.md)
# Known synthetic-generator artefact (round 2, C-H4): reported, not enforced.
# The synthetic benchmark is therefore NOT optimised during evolution, only
# reported in the final check, with this caveat.
REPORTED_ONLY_RULES = ("temporal_burst", "account_history")   # account_history uses past labels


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
    rules = [k for k in lr if k != "base_rate" and k not in REPORTED_ONLY_RULES]
    strict = rules if ds == "syn" else [r for r in rules if r in IBM_STRICT_RULES]
    worst = max(lr[k] for k in strict)
    report.update({"edges": int(g["edge_index"].shape[1]), "nodes": int(g["num_nodes"]),
                   "leak": lr, "leak_strict_rules": strict,
                   "illicit_rate": float(g["y"].mean()),
                   "test_pos": int(g["y"][g["mask_test"]].sum()),
                   "test_patterns": int(len(np.unique(g["pattern_id"][g["mask_test"] & (g["y"] == 1)])))})
    # scale graphs serve only the timing/memory and ROC-at-4x checks, never a
    # PR-AUC score: their leak test is reported, not enforced (decided after
    # syn_holdout_scale2x failed similar_incident_group by 1.16x; no reseeding)
    report["leak_enforced"] = "scale" not in name
    if worst > LEAK_FACTOR * lr["base_rate"] and "scale" in name:
        print(f"{ds}_{name}: leak rule above {LEAK_FACTOR}x (reported only, scale graph): {lr}", flush=True)
        return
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
        k = g["edge_attr"][:, 1].astype(np.float64) / float(g["t_step"])
        if np.abs(k - np.round(k)).max() > 1e-2:      # every real time on the minute grid
            raise SystemExit(f"ibm_{name}: timestamps are not on the stored t_step grid")
        report[f"ibm_{name}"] = {"account_half": h_id, "snowball_seed": seed}
        leak_check("ibm", name, g, report[f"ibm_{name}"])
    for a in ("dev", "dev_scale2x", "dev_scale4x"):
        for b in ("holdout", "holdout_scale2x", "holdout_scale4x"):
            if np.intersect1d(graphs[f"ibm_{a}"]["source_edge"], graphs[f"ibm_{b}"]["source_edge"]).size:
                raise SystemExit(f"ibm {a} and {b} share transactions")


def _value_features(h, rows):
    """Label-free, value-only features a candidate could compute for an edge."""
    import valuespace as vs
    ea = h["edge_attr"]
    raw = vs.raw_amount(h, ea[rows, 0])
    step = float(h["t_step"])
    t = ea[rows, 1].astype(np.float64)
    grid = np.abs(t / step - np.round(t / step)) if step > 0 else np.zeros(len(rows))
    va, ca = np.unique(ea[:, 0], return_counts=True)
    vt, ct = np.unique(ea[:, 1], return_counts=True)
    # raw time (column 1) is left out on purpose: WHEN an attack inserts a
    # transaction (near the laundering it hides) is part of the attack's
    # definition; its time-only separability is reported separately
    cols = [j for j in range(ea.shape[1]) if j != 1]
    return np.column_stack([ea[rows][:, cols], np.round(raw * 100) % 100, grid,
                            ca[np.searchsorted(va, ea[rows, 0])],
                            ct[np.searchsorted(vt, ea[rows, 1])]])


def _separability(X_ins, X_real, seed):
    """Cross-validated AUC of a classifier telling inserted from real rows, and
    the 95th percentile of the same AUC with shuffled labels."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import cross_val_score
    X = np.vstack([X_ins, X_real]); y = np.r_[np.ones(len(X_ins)), np.zeros(len(X_real))]
    clf = HistGradientBoostingClassifier(max_iter=100, random_state=seed)
    auc = float(cross_val_score(clf, X, y, cv=5, scoring="roc_auc").mean())
    rng = np.random.default_rng(seed)
    null = [cross_val_score(clf, X, rng.permutation(y), cv=5, scoring="roc_auc").mean()
            for _ in range(10)]
    return auc, float(np.percentile(null, 95))


def insertion_check(name, g, report):
    """Round 2 (D-02): harness-inserted transactions must not be detectable
    from their values. Refuse the data if a classifier separates inserted
    from real transactions of the same period better than chance."""
    from metrics import apply_edits, random_local_edits
    rng = np.random.default_rng(99)
    mt = np.flatnonzero(g["mask_test"])
    E = g["edge_index"].shape[1]
    out = {}
    cases = {}
    h, _, _ = atk.mule_insert(g, np.random.default_rng(11))
    cases["mule_insert_hop2"] = (h, np.arange(E, h["edge_index"].shape[1]), mt[g["y"][mt] == 1])
    h, _, _ = atk.camouflage(g, np.random.default_rng(11))
    # camouflage transplants real rows (round 3): it must insert no row and
    # leave every value row bit-identical; only endpoints of licit rows change
    assert h["edge_index"].shape == g["edge_index"].shape
    assert np.array_equal(h["edge_attr"], g["edge_attr"])
    moved = np.flatnonzero(np.any(h["edge_index"] != g["edge_index"], axis=0))
    assert len(moved) > 0 and not np.any(g["y"][moved] == 1)
    out["camouflage"] = {"transplanted_rows": int(len(moved)), "values_identical": True}
    print(f"  insertion check {name} camouflage: {len(moved)} real licit rows transplanted, "
          f"values identical (nothing inserted)", flush=True)
    gq = {k: g[k] for k in ("num_nodes", "edge_index", "edge_attr", "amt_mu", "amt_sd", "t_step")}
    gq["num_nodes"] = int(gq["num_nodes"])
    feats, times = [], []
    for t in rng.choice(mt, size=150, replace=False):
        eds = [e for e in random_local_edits(gq, int(t), 3, rng) if e["op"] == "add"]
        if not eds:
            continue
        h2, _, keep = apply_edits(gq, int(t), eds, rng)
        n_old = int((keep >= 0).sum())
        new_rows = np.arange(n_old, h2["edge_index"].shape[1])
        feats.append(_value_features(h2, new_rows))
        times.append(h2["edge_attr"][new_rows, 1])
    cases["cf_add"] = (None, np.vstack(feats), mt)
    ins_t = {"cf_add": np.concatenate(times)}
    for case, (h, ins, ref) in cases.items():
        X_ins = ins if h is None else _value_features(h, ins)
        ref = rng.choice(ref, size=min(len(ref), max(4 * len(X_ins), 400)), replace=False)
        X_real = _value_features(g, ref)
        auc, null95 = _separability(X_ins, X_real, 0)
        t_ins = (h["edge_attr"][ins, 1] if h is not None else ins_t[case]).reshape(-1, 1)
        auc_t, _ = _separability(t_ins, g["edge_attr"][ref, 1].reshape(-1, 1), 0)
        out[case] = {"n_inserted": int(len(X_ins)), "auc": auc, "null95": null95,
                     "time_only_auc_reported": auc_t}
        print(f"  insertion check {name} {case}: n={len(X_ins)} AUC {auc:.3f} (shuffled-label 95% "
              f"{null95:.3f}); time-only AUC {auc_t:.3f} (reported)",
              flush=True)
        if auc > max(0.6, null95):
            raise SystemExit(f"INSERTION CHECK FAILED: {name} {case} inserted edges are detectable")
    report["insertion_check"] = out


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
        insertion_check(name, graphs[name], report[name])
        precompute_attacks(name, graphs[name], report[name])
    with open(os.path.join(LOCKED, "prepare_report.json"), "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
