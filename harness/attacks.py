"""Structural attacks under the criminal threat model (v1).

Threat model: the attacker controls the mule accounts that took part in
laundering and only its own illicit test-period transactions. Every attack
returns (perturbed graph, idx_a, idx_b): the score of ORIGINAL test edge i
on the perturbed graph is mean(p[idx_a[i]], p[idx_b[i]]) (idx_a == idx_b for
single-edge mappings), so PR-AUC is always computed on the same transactions
with the same labels.

Paper-1 attacks (receiver rewiring, nothing added or removed):
  rewire_random   best of K random criminal rewirings, judged on the
                  reference surrogate (Paper 1's uniform baseline is best-of-50)
  rewire_search   coordinate-wise search on the surrogate: disjoint groups of
                  edges are rewired per probe, so each edge's effect is
                  measured without all other edges perturbed at once
Extended stress tests (outside Paper 1's threat model, reported separately):
  mule_insert     u->v becomes u->m->v through a new account; second hop pays a
                  small fee and happens a random short time later
  node_bypass     a criminal intermediary is skipped: u->m, m->v of the same
                  pattern collapse into one u->v transfer
  camouflage      criminal senders add cover payments to popular accounts, with
                  amounts, formats and times drawn like licit traffic
Attack graphs are precomputed once against a fixed reference surrogate
(transfer setting) and stored in locked/; `rewire_adaptive` (evaluate_core)
additionally queries the candidate itself. All fingerprints that review found
(new node ids, exact copied amounts/timestamps) are removed: ids are permuted
per query and every new value is freshly drawn.
"""

from __future__ import annotations

import numpy as np

RHO = 0.3                     # fraction of illicit test edges the attacker may touch


def criminal_accounts(g):
    """Accounts that took part in any laundering (the attacker's own)."""
    return np.unique(g["edge_index"][:, g["y"] == 1])


def _eligible(g):
    return np.flatnonzero((g["y"] == 1) & g["mask_test"])


def _budget(g):
    return max(1, int(round(RHO * len(_eligible(g)))))


def _copy(g):
    return {"num_nodes": int(g["num_nodes"]), "edge_index": g["edge_index"].copy(),
            "edge_attr": g["edge_attr"].copy()}


def _identity(g):
    E = g["edge_index"].shape[1]
    return np.arange(E), np.arange(E)


def _licit_like_attr(g, rng, n, ts):
    """Feature rows drawn from the licit marginal: amount, format; given times."""
    licit = np.flatnonzero(g["y"] == 0)
    rows = g["edge_attr"][rng.choice(licit, size=n)].copy()
    rows[:, 0] += rng.normal(0, 0.05, size=n)          # fresh amount, not a copy
    rows[:, 1] = np.clip(ts, 0.0, 1.0)
    return rows.astype(np.float32)


def _random_rewire(g, rng, chosen, crim):
    h = _copy(g)
    for e in chosen:
        s, d = h["edge_index"][:, e]
        cand = crim[(crim != s) & (crim != d)]
        if len(cand):
            h["edge_index"][1, e] = rng.choice(cand)
    return h


def rewire_random(g, rng, surrogate, k_samples=10):
    crim, elig, k = criminal_accounts(g), _eligible(g), _budget(g)
    best, best_score = None, np.inf
    for _ in range(k_samples):
        h = _random_rewire(g, rng, rng.choice(elig, size=min(k, len(elig)), replace=False), crim)
        s = surrogate(h)[elig].mean()
        if s < best_score:
            best, best_score = h, s
    return (best, *_identity(g))


def rewire_search(g, rng, surrogate, groups=6, tries=8):
    crim, elig, k = criminal_accounts(g), _eligible(g), _budget(g)
    base = surrogate(g)[elig]
    best_drop = np.zeros(len(elig))
    best_tgt = g["edge_index"][1, elig].copy()
    for _ in range(tries):
        part = rng.integers(groups, size=len(elig))
        for grp in range(groups):
            sel = np.flatnonzero(part == grp)
            if len(sel) == 0:
                continue
            h = _random_rewire(g, rng, elig[sel], crim)
            drop = base[sel] - surrogate(h)[elig[sel]]
            better = drop > best_drop[sel]
            best_drop[sel[better]] = drop[better]
            best_tgt[sel[better]] = h["edge_index"][1, elig[sel[better]]]
    top = np.argsort(-best_drop, kind="stable")[:k]
    top = top[best_drop[top] > 0]
    h = _copy(g)
    h["edge_index"][1, elig[top]] = best_tgt[top]
    return (h, *_identity(g))


def mule_insert(g, rng, surrogate=None):
    elig, k = _eligible(g), _budget(g)
    chosen = rng.choice(elig, size=min(k, len(elig)), replace=False)
    h = _copy(g)
    n0, E = h["num_nodes"], h["edge_index"].shape[1]
    if len(chosen) == 0:
        return (h, *_identity(g))
    mules = n0 + np.arange(len(chosen))
    dst = h["edge_index"][1, chosen].copy()
    h["edge_index"][1, chosen] = mules                     # first hop keeps the edge id
    hop2 = h["edge_attr"][chosen].copy()
    hop2[:, 0] += np.log(rng.uniform(0.97, 0.995, size=len(chosen))) / 1.0
    hop2[:, 1] = np.clip(hop2[:, 1] + rng.uniform(0.001, 0.03, size=len(chosen)), 0, 1)
    h["num_nodes"] = n0 + len(chosen)
    h["edge_index"] = np.concatenate([h["edge_index"], np.stack([mules, dst])], 1)
    h["edge_attr"] = np.concatenate([h["edge_attr"], hop2.astype(np.float32)], 0)
    idx_a, idx_b = _identity(g)
    idx_b = idx_b.copy()
    idx_b[chosen] = E + np.arange(len(chosen))              # flow score = mean of both hops
    return h, idx_a, idx_b


def node_bypass(g, rng, surrogate=None):
    ei, y, pat, mt = g["edge_index"], g["y"], g["pattern_id"], g["mask_test"]
    elig = _eligible(g)
    # candidate pairs (u->m, m->v) inside the same pattern, in time order
    pairs = []
    by_pat = {}
    for e in elig:
        by_pat.setdefault(int(pat[e]), []).append(int(e))
    for es in by_pat.values():
        es.sort(key=lambda e: g["edge_attr"][e, 1])
        for e_in in es:
            m = ei[1, e_in]
            for e_out in es:
                if ei[0, e_out] == m and g["edge_attr"][e_out, 1] >= g["edge_attr"][e_in, 1] \
                        and ei[1, e_out] != ei[0, e_in]:
                    pairs.append((e_in, e_out))
                    break
    order = rng.permutation(len(pairs))
    budget = _budget(g)                                    # in edges removed, like others
    used, merged = set(), {}
    for i in order:
        if len(merged) >= budget:
            break
        e_in, e_out = pairs[i]
        if e_in in used or e_out in used:
            continue
        used.update((e_in, e_out))
        merged[e_out] = e_in
    h = _copy(g)
    for e_out, e_in in merged.items():
        h["edge_index"][1, e_in] = ei[1, e_out]           # u->m becomes u->v
    keep = np.ones(ei.shape[1], dtype=bool)
    keep[list(merged)] = False
    new_id = -np.ones(ei.shape[1], dtype=np.int64)
    new_id[keep] = np.arange(keep.sum())
    h["edge_index"], h["edge_attr"] = h["edge_index"][:, keep], h["edge_attr"][keep]
    idx = new_id.copy()
    for e_out, e_in in merged.items():                     # collapsed transfer stands for both
        idx[e_out] = new_id[e_in]
    assert (idx >= 0).all()
    return h, idx, idx


def camouflage(g, rng, surrogate=None, per_edge=3):
    ei = g["edge_index"]
    elig, k = _eligible(g), _budget(g)
    chosen = rng.choice(elig, size=min(k, len(elig)), replace=False)
    h = _copy(g)
    if len(chosen) == 0:
        return (h, *_identity(g))
    indeg = np.bincount(ei[1], minlength=g["num_nodes"]).astype(float) + 1.0
    src = np.repeat(ei[0, chosen], per_edge)
    dst = rng.choice(g["num_nodes"], size=len(src), p=indeg / indeg.sum())
    ok = dst != src
    ts = np.repeat(g["edge_attr"][chosen, 1], per_edge) + rng.uniform(-0.02, 0.02, size=len(src))
    attr = _licit_like_attr(g, rng, len(src), ts)
    h["edge_index"] = np.concatenate([ei, np.stack([src[ok], dst[ok]])], 1)
    h["edge_attr"] = np.concatenate([g["edge_attr"], attr[ok]], 0)
    return (h, *_identity(g))


PRECOMPUTED = {
    "rewire_random": rewire_random,
    "rewire_search": rewire_search,
    "mule_insert": mule_insert,
    "node_bypass": node_bypass,
    "camouflage": camouflage,
}
PAPER1 = ("rewire_random", "rewire_search", "rewire_adaptive")
