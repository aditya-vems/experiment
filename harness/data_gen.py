"""Synthetic AML transaction multigraph with planted laundering patterns.

A miniature, CPU-sized stand-in for IBM AML (Altman et al., NeurIPS 2023):
directed multigraph, accounts are nodes, transactions are edges with
features, and each transaction is labelled licit (0) or illicit (1).

Illicit transactions come from planted laundering typologies used in the
IBM generator: fan-out, fan-in, cycle, scatter-gather, gather-scatter,
bipartite stack and chain. Licit traffic is heavy-tailed random payments
plus recurring payments (parallel edges), so the multigraph structure
matters. Amount signals are deliberately weak, so detection must rely on
structure, as in the real benchmark.

Edge features (float32, 5 columns):
  0 log1p(amount) z-scored
  1 timestamp in [0, 1]
  2..4 one-hot payment format (wire, ach, card)

Splits are temporal (like the multigraph paper): train = edges before
t=0.6, val labels on [0.6, 0.8), test labels on [0.8, 1.0]. The model
always sees every earlier edge as context.
"""

from __future__ import annotations

import numpy as np

PATTERNS = ("fan_out", "fan_in", "cycle", "scatter_gather", "gather_scatter",
            "stack", "chain")


def _amounts(rng, n, base):
    return base * rng.lognormal(0.0, 0.6, size=n)


def generate(num_nodes: int, seed: int, licit_per_node: float = 7.0,
             num_patterns: int | None = None) -> dict:
    rng = np.random.default_rng(seed)
    src, dst, amt, ts, fmt, lab, pat = [], [], [], [], [], [], []

    def add(s, d, a, t, f, y, p=-1):
        src.append(s); dst.append(d); amt.append(a); ts.append(t)
        fmt.append(f); lab.append(y); pat.append(p)

    # Licit traffic: preferential-attachment-ish receivers, random senders.
    pop = rng.pareto(1.5, size=num_nodes) + 1.0
    pop /= pop.sum()
    n_licit = int(licit_per_node * num_nodes)
    s = rng.integers(0, num_nodes, n_licit)
    d = rng.choice(num_nodes, n_licit, p=pop)
    keep = s != d
    for a, b, t, f, m in zip(s[keep], d[keep], rng.random(keep.sum()),
                             rng.choice(3, keep.sum(), p=[0.3, 0.4, 0.3]),
                             _amounts(rng, keep.sum(), 300.0)):
        add(int(a), int(b), float(m), float(t), int(f), 0)
    # Recurring licit payments -> parallel edges (salary, rent, subscriptions).
    for _ in range(num_nodes // 3):
        a, b = rng.integers(0, num_nodes, 2)
        if a == b:
            continue
        base = float(_amounts(rng, 1, 800.0)[0])
        for k in range(rng.integers(3, 8)):
            add(int(a), int(b), base * rng.uniform(0.95, 1.05),
                float(min(1.0, rng.random() * 0.2 + k * 0.15)), 1, 0)

    # Planted laundering patterns.
    if num_patterns is None:
        num_patterns = max(8, num_nodes // 25)
    for p in range(num_patterns):
        kind = PATTERNS[p % len(PATTERNS)]
        t0 = rng.random() * 0.9
        f = int(rng.choice(3, p=[0.6, 0.2, 0.2]))
        base = float(_amounts(rng, 1, 2000.0)[0])
        k = int(rng.integers(3, 7))
        nodes = rng.choice(num_nodes, k + 2, replace=False).tolist()
        dt = lambda: float(min(1.0, t0 + rng.random() * 0.08))
        if kind == "fan_out":
            for v in nodes[1:k + 1]:
                add(nodes[0], v, base / k * rng.uniform(0.9, 1.1), dt(), f, 1, p)
        elif kind == "fan_in":
            for v in nodes[1:k + 1]:
                add(v, nodes[0], base / k * rng.uniform(0.9, 1.1), dt(), f, 1, p)
        elif kind == "cycle":
            cyc = nodes[:k]
            for i in range(k):
                add(cyc[i], cyc[(i + 1) % k], base * (0.97 ** i), dt(), f, 1, p)
        elif kind == "scatter_gather":
            a, z, mids = nodes[0], nodes[1], nodes[2:k + 2]
            for v in mids:
                add(a, v, base / k, dt(), f, 1, p)
                add(v, z, base / k * 0.98, dt(), f, 1, p)
        elif kind == "gather_scatter":
            hub, ins, outs = nodes[0], nodes[1:3], nodes[3:k + 2]
            for v in ins:
                add(v, hub, base / 2, dt(), f, 1, p)
            for v in outs:
                add(hub, v, base / len(outs), dt(), f, 1, p)
        elif kind == "stack":
            left, right = nodes[:k // 2 + 1], nodes[k // 2 + 1:]
            for u in left:
                for v in right:
                    add(u, v, base / (len(left) * len(right)), dt(), f, 1, p)
        else:  # chain
            ch = nodes[:k + 1]
            for i in range(k):
                add(ch[i], ch[i + 1], base * (0.98 ** i), dt(), f, 1, p)

    src = np.array(src, dtype=np.int64); dst = np.array(dst, dtype=np.int64)
    amt = np.array(amt); ts = np.array(ts, dtype=np.float32)
    order = np.argsort(ts, kind="stable")
    src, dst, amt, ts = src[order], dst[order], amt[order], ts[order]
    fmt = np.array(fmt)[order]; lab = np.array(lab, dtype=np.int64)[order]
    pat = np.array(pat, dtype=np.int64)[order]

    la = np.log1p(amt)
    edge_attr = np.zeros((len(src), 5), dtype=np.float32)
    edge_attr[:, 0] = (la - la.mean()) / (la.std() + 1e-8)
    edge_attr[:, 1] = ts
    edge_attr[np.arange(len(src)), 2 + fmt] = 1.0
    return {
        "num_nodes": np.int64(num_nodes),
        "edge_index": np.stack([src, dst]),
        "edge_attr": edge_attr,
        "y": lab,
        "pattern_id": pat,
    }


def split_masks(ts: np.ndarray) -> dict:
    return {
        "train": ts < 0.6,
        "val": (ts >= 0.6) & (ts < 0.8),
        "test": ts >= 0.8,
    }


def build_dataset(out_path: str, num_nodes: int, seed: int) -> dict:
    g = generate(num_nodes, seed)
    m = split_masks(g["edge_attr"][:, 1])
    np.savez_compressed(out_path, **g, **{f"mask_{k}": v for k, v in m.items()})
    return {
        "nodes": int(num_nodes),
        "edges": int(g["edge_index"].shape[1]),
        "illicit_rate": float(g["y"].mean()),
        "test_edges": int(m["test"].sum()),
        "test_illicit": int(g["y"][m["test"]].sum()),
    }
