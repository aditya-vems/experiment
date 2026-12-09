"""Synthetic AML transaction multigraph with planted laundering patterns (v1).

A CPU-sized stand-in for IBM AML (Altman et al., NeurIPS 2023): directed
multigraph, accounts = nodes, transactions = edges with features, each
transaction labelled licit (0) or illicit (1).

Design rules (added after review found label leaks in v0):
  * No single feature separates the classes. Illicit and licit amounts come
    from the same base distribution, every amount gets its own noise and is
    rounded to cents, payment formats use the same distribution for both
    classes, timestamps are never clipped.
  * Licit look-alikes: payroll fan-outs, split-invoice fan-ins and
    pass-through forwarding exist at a similar rate to laundering patterns,
    so "a group of similar payments" is not by itself a label.
  * What remains distinctive is structure the IBM generator plants and that
    licit traffic rarely forms: cycles, scatter-gather, gather-scatter,
    bipartite stacks and multi-hop chains through a reused pool of mule
    accounts. Detecting it requires reasoning over the multigraph.
  * The base rate is stationary over time (patterns start uniformly).
  * `leak_report` fits trivial per-edge rules; the sealing step refuses data
    on which any of them reaches AP > 3x the base rate.

Edge features (float32, 5 columns): 0 log1p(amount) z-scored; 1 timestamp in
[0,1]; 2..4 one-hot payment format (wire, ach, card).
Temporal splits: train t<0.6, val [0.6,0.8), test >=0.8.
"""

from __future__ import annotations

import numpy as np

PATTERNS = ("fan_out", "fan_in", "cycle", "scatter_gather", "gather_scatter",
            "stack", "chain")
FORMAT_P = [0.3, 0.4, 0.3]


def _amount(rng, base, n=None, spread=0.12):
    a = base * rng.uniform(1 - spread, 1 + spread, size=n)
    return np.round(a, 2)


def _base(rng):
    return float(rng.lognormal(np.log(600.0), 0.9))


def generate(num_nodes: int, seed: int, licit_per_node: float = 7.0,
             pattern_every: int = 25, mule_frac: float = 0.06) -> dict:
    rng = np.random.default_rng(seed)
    rows = []                                    # (src, dst, amount, t, fmt, y, pattern)

    def add(s, d, a, t, f, y, p=-1):
        rows.append((int(s), int(d), float(a), float(t), int(f), int(y), int(p)))

    def window(width):
        t0 = rng.uniform(0.0, 1.0 - width)
        return lambda: float(t0 + rng.uniform(0.0, width))

    # --- licit background: heavy-tailed receivers, random senders ------------
    pop = rng.pareto(1.5, size=num_nodes) + 1.0
    pop /= pop.sum()
    n_bg = int(licit_per_node * num_nodes)
    s = rng.integers(0, num_nodes, n_bg)
    d = rng.choice(num_nodes, n_bg, p=pop)
    for a, b in zip(s, d):
        if a != b:
            add(a, b, _amount(rng, _base(rng), spread=0.0), rng.random(),
                rng.choice(3, p=FORMAT_P), 0)
    # recurring licit payments -> parallel edges
    for _ in range(num_nodes // 3):
        a, b = rng.choice(num_nodes, 2, replace=False)
        base, f = _base(rng), rng.choice(3, p=FORMAT_P)
        for t in np.sort(rng.random(rng.integers(3, 8))):
            add(a, b, _amount(rng, base, spread=0.03), t, f, 0)

    n_patterns = max(8, num_nodes // pattern_every)
    # --- licit look-alikes (same group statistics as laundering) ------------
    for _ in range(n_patterns):
        kind = rng.integers(3)
        k = int(rng.integers(3, 8))
        nodes = rng.choice(num_nodes, k + 1, replace=False)
        base, f, tw = _base(rng), rng.choice(3, p=FORMAT_P), window(rng.uniform(0.02, 0.1))
        if kind == 0:                            # payroll fan-out
            for v in nodes[1:]:
                add(nodes[0], v, _amount(rng, base), tw(), f, 0)
        elif kind == 1:                          # split-invoice fan-in
            for v in nodes[1:]:
                add(v, nodes[0], _amount(rng, base), tw(), f, 0)
        else:                                    # pass-through forwarding (2 hops)
            add(nodes[0], nodes[1], _amount(rng, base), tw(), f, 0)
            add(nodes[1], nodes[2], _amount(rng, base * 0.98), tw(), f, 0)

    # --- laundering patterns through a reused mule pool ----------------------
    mules = rng.choice(num_nodes, max(10, int(mule_frac * num_nodes)), replace=False)

    def pick(m):
        out = set()
        while len(out) < m:
            out.add(int(rng.choice(mules)) if rng.random() < 0.7 else int(rng.integers(num_nodes)))
        return list(out)

    for p in range(n_patterns):
        kind = PATTERNS[p % len(PATTERNS)]
        k = int(rng.integers(3, 7))
        nodes = pick(k + 2)
        base, f, tw = _base(rng), rng.choice(3, p=FORMAT_P), window(rng.uniform(0.02, 0.1))
        if kind == "fan_out":
            for v in nodes[1:k + 1]:
                add(nodes[0], v, _amount(rng, base), tw(), f, 1, p)
        elif kind == "fan_in":
            for v in nodes[1:k + 1]:
                add(v, nodes[0], _amount(rng, base), tw(), f, 1, p)
        elif kind == "cycle":
            for i in range(k):
                add(nodes[i], nodes[(i + 1) % k], _amount(rng, base * 0.97 ** i), tw(), f, 1, p)
        elif kind == "scatter_gather":
            a, z, mids = nodes[0], nodes[1], nodes[2:k + 2]
            for v in mids:
                add(a, v, _amount(rng, base), tw(), f, 1, p)
                add(v, z, _amount(rng, base * 0.98), tw(), f, 1, p)
        elif kind == "gather_scatter":
            hub, ins, outs = nodes[0], nodes[1:3], nodes[3:k + 2]
            for v in ins:
                add(v, hub, _amount(rng, base), tw(), f, 1, p)
            for v in outs:
                add(hub, v, _amount(rng, base * 0.97), tw(), f, 1, p)
        elif kind == "stack":
            left, right = nodes[:k // 2 + 1], nodes[k // 2 + 1:]
            for u in left:
                for v in right:
                    add(u, v, _amount(rng, base), tw(), f, 1, p)
        else:  # chain
            for i in range(k):
                add(nodes[i], nodes[i + 1], _amount(rng, base * 0.98 ** i), tw(), f, 1, p)

    arr = np.array(rows, dtype=np.float64)
    arr = arr[np.argsort(arr[:, 3], kind="stable")]
    src, dst = arr[:, 0].astype(np.int64), arr[:, 1].astype(np.int64)
    amt, ts, fmt = arr[:, 2], arr[:, 3].astype(np.float32), arr[:, 4].astype(np.int64)
    la = np.log1p(amt)
    edge_attr = np.zeros((len(arr), 5), dtype=np.float32)
    edge_attr[:, 0] = (la - la.mean()) / (la.std() + 1e-8)
    edge_attr[:, 1] = ts
    edge_attr[np.arange(len(arr)), 2 + fmt] = 1.0
    return {
        "num_nodes": np.int64(num_nodes),
        "edge_index": np.stack([src, dst]),
        "edge_attr": edge_attr,
        "y": arr[:, 5].astype(np.int64),
        "pattern_id": arr[:, 6].astype(np.int64),
        "mules": np.sort(mules).astype(np.int64),
    }


def split_masks(ts: np.ndarray) -> dict:
    return {"train": ts < 0.6, "val": (ts >= 0.6) & (ts < 0.8), "test": ts >= 0.8}


def _ap(y, s):
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, s))


def leak_report(g: dict) -> dict:
    """AP of trivial label-free rules on the test split (higher of s and -s)."""
    ea, ei, y = g["edge_attr"], g["edge_index"], g["y"]
    m = g["mask_test"] if "mask_test" in g else split_masks(ea[:, 1])["test"]
    n = int(g["num_nodes"])
    rules = {"amount": ea[:, 0], "timestamp": ea[:, 1]}
    for j in range(2, ea.shape[1]):                   # every categorical column
        rules[f"col{j}"] = ea[:, j]
    vals, counts = np.unique(ea[:, 0], return_counts=True)
    rules["dup_amount"] = counts[np.searchsorted(vals, ea[:, 0])].astype(float)
    deg = np.bincount(ei[0], minlength=n) + np.bincount(ei[1], minlength=n)
    rules["endpoint_degree"] = (deg[ei[0]] + deg[ei[1]]).astype(float)
    # B's heuristic: incident edges with similar amount, time and same format
    key_t = np.floor(ea[:, 1] / 0.05).astype(np.int64)
    key_a = np.floor(ea[:, 0] / 0.1).astype(np.int64)
    fmt = ea[:, 2:].argmax(1)
    sim = np.zeros(len(y))
    from collections import Counter
    for side in (0, 1):
        c = Counter(zip(ei[side].tolist(), key_t.tolist(), key_a.tolist(), fmt.tolist()))
        sim += np.array([c[k] for k in zip(ei[side].tolist(), key_t.tolist(),
                                            key_a.tolist(), fmt.tolist())], dtype=float)
    rules["similar_incident_group"] = sim
    out = {"base_rate": float(y[m].mean())}
    for k, s in rules.items():
        out[k] = max(_ap(y[m], s[m]), _ap(y[m], -s[m]))
    return out


def build_dataset(out_path: str, num_nodes: int, seed: int) -> dict:
    g = generate(num_nodes, seed)
    m = split_masks(g["edge_attr"][:, 1])
    np.savez_compressed(out_path, **g, **{f"mask_{k}": v for k, v in m.items()})
    yt, pt = g["y"][m["test"]], g["pattern_id"][m["test"]]
    return {"nodes": int(num_nodes), "edges": int(g["edge_index"].shape[1]),
            "illicit_rate": float(g["y"].mean()), "test_edges": int(m["test"].sum()),
            "test_illicit": int(yt.sum()), "test_patterns": int(len(np.unique(pt[yt == 1])))}
