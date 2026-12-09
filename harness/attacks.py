"""Black-box structural attacks under the criminal threat model.

The attacker controls only criminal accounts (accounts that ever sent or
received an illicit transaction) and only its own illicit test-period
transactions. Every attack returns a perturbed graph plus a scorer that
maps the model's per-edge probabilities on the perturbed graph back onto
the ORIGINAL test edges, so PR-AUC is always computed on the same
transactions and labels.

Attacks (each at budget rho = fraction of illicit test edges):
  rewire_random  : redirect receiver to a random criminal account (Paper 1 uniform)
  rewire_search  : query-based search; R random redirects per edge, keep the
                   one that most lowers that edge's score, then the top-rho
                   edges by score drop (black-box analogue of PR-BCD)
  mule_insert    : node insertion; u->v becomes u->m->v through a new account
  node_bypass    : node deletion; a criminal intermediary m is removed and
                   u->m, m->v collapse into one u->v transfer
  camouflage     : edge insertion; criminal accounts send licit-looking cover
                   payments to popular licit accounts
Black-box queries keep the attack model-agnostic and let the candidate
stay inside its sandbox (no gradients cross the boundary).
"""

from __future__ import annotations

import numpy as np


def criminal_accounts(g):
    ei, y = g["edge_index"], g["y"]
    return np.unique(ei[:, y == 1])


def _copy(g):
    return {"num_nodes": int(g["num_nodes"]), "edge_index": g["edge_index"].copy(),
            "edge_attr": g["edge_attr"].copy()}


def _eligible(g, rng, rho):
    elig = np.flatnonzero((g["y"] == 1) & g["mask_test"])
    k = max(1, int(round(rho * len(elig))))
    return rng.choice(elig, size=min(k, len(elig)), replace=False), elig


def _identity_scorer(p):
    return p


def rewire_random(g, rng, rho, query=None):
    crim = criminal_accounts(g)
    chosen, _ = _eligible(g, rng, rho)
    h = _copy(g)
    for e in chosen:
        s, d = h["edge_index"][:, e]
        for _ in range(20):
            t = int(rng.choice(crim))
            if t != s and t != d:
                h["edge_index"][1, e] = t
                break
    return h, _identity_scorer


def rewire_search(g, rng, rho, query, tries: int = 6):
    crim = criminal_accounts(g)
    _, elig = _eligible(g, rng, rho)
    k = max(1, int(round(rho * len(elig))))
    base = query(g)[elig]
    best_drop = np.zeros(len(elig))
    best_tgt = g["edge_index"][1, elig].copy()
    for _ in range(tries):
        h = _copy(g)
        tg = rng.choice(crim, size=len(elig))
        bad = (tg == h["edge_index"][0, elig]) | (tg == h["edge_index"][1, elig])
        tg[bad] = h["edge_index"][1, elig][bad]
        h["edge_index"][1, elig] = tg
        drop = base - query(h)[elig]
        better = drop > best_drop
        best_drop[better] = drop[better]
        best_tgt[better] = tg[better]
    top = np.argsort(-best_drop)[:k]
    h = _copy(g)
    h["edge_index"][1, elig[top]] = best_tgt[top]
    return h, _identity_scorer


def mule_insert(g, rng, rho, query=None):
    chosen, _ = _eligible(g, rng, rho)
    h = _copy(g)
    n0, E = h["num_nodes"], h["edge_index"].shape[1]
    new_src, new_dst, new_attr = [], [], []
    for i, e in enumerate(chosen):
        s, d = h["edge_index"][:, e]
        m = n0 + i
        h["edge_index"][1, e] = m            # first hop keeps the edge id
        a = h["edge_attr"][e].copy()
        a[1] = min(1.0, a[1] + 0.002)        # second hop a moment later
        new_src.append(m); new_dst.append(d); new_attr.append(a)
    h["num_nodes"] = n0 + len(chosen)
    h["edge_index"] = np.concatenate([h["edge_index"], np.array([new_src, new_dst])], 1)
    h["edge_attr"] = np.concatenate([h["edge_attr"], np.array(new_attr, dtype=np.float32)], 0)
    second = dict(zip(chosen.tolist(), range(E, E + len(chosen))))

    def scorer(p):
        out = p[:E].copy()
        for e, j in second.items():          # flow detected if either hop is flagged
            out[e] = max(p[e], p[j])
        return out
    return h, scorer


def node_bypass(g, rng, rho, query=None):
    """Remove criminal intermediaries m with illicit test in- and out-edges."""
    ei, y, mt = g["edge_index"], g["y"], g["mask_test"]
    ill = np.flatnonzero((y == 1) & mt)
    ins, outs = {}, {}
    for e in ill:
        outs.setdefault(int(ei[0, e]), []).append(e)
        ins.setdefault(int(ei[1, e]), []).append(e)
    mids = [m for m in ins if m in outs]
    k = max(1, int(round(rho * len(mids)))) if mids else 0
    chosen = rng.choice(mids, size=k, replace=False) if k else []
    h = _copy(g)
    merged = {}                              # original edge -> surviving edge id
    drop = set()
    for m in chosen:
        for e_in, e_out in zip(ins[m], outs[m]):
            if e_in in drop or e_out in drop or e_in in merged or e_out in merged:
                continue
            h["edge_index"][1, e_in] = ei[1, e_out]     # u->m becomes u->v
            drop.add(e_out)
            merged[e_out] = e_in
    keep = np.array([e not in drop for e in range(ei.shape[1])])
    new_id = -np.ones(ei.shape[1], dtype=np.int64)
    new_id[keep] = np.arange(keep.sum())
    h["edge_index"] = h["edge_index"][:, keep]
    h["edge_attr"] = h["edge_attr"][keep]

    def scorer(p):
        out = np.zeros(ei.shape[1], dtype=np.float32)
        out[keep] = p
        for e_out, e_in in merged.items():   # the collapsed transfer stands for both
            out[e_out] = p[new_id[e_in]]
        return out
    return h, scorer


def camouflage(g, rng, rho, query=None):
    ei, y = g["edge_index"], g["y"]
    chosen, _ = _eligible(g, rng, rho)
    licit = np.flatnonzero(y == 0)
    indeg = np.bincount(ei[1], minlength=g["num_nodes"]).astype(float)
    pop = indeg / indeg.sum()
    h = _copy(g)
    E = ei.shape[1]
    src, dst, attr = [], [], []
    for e in chosen:
        s = int(ei[0, e])
        for _ in range(3):
            src.append(s)
            dst.append(int(rng.choice(g["num_nodes"], p=pop)))
            a = g["edge_attr"][int(rng.choice(licit))].copy()
            a[1] = g["edge_attr"][e, 1]
            attr.append(a)
    h["edge_index"] = np.concatenate([ei, np.array([src, dst])], 1)
    h["edge_attr"] = np.concatenate([g["edge_attr"], np.array(attr, dtype=np.float32)], 0)
    return h, lambda p: p[:E]


ATTACKS = {
    "rewire_random": rewire_random,
    "rewire_search": rewire_search,
    "mule_insert": mule_insert,
    "node_bypass": node_bypass,
    "camouflage": camouflage,
}
