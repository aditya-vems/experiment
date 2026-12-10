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
  mule_insert     u->v becomes u->m->v through an existing ordinary account m;
                  second hop pays a small fee and happens a short time later
  node_bypass     a criminal intermediary is skipped: u->m, m->v of the same
                  pattern collapse into one u->v transfer
  camouflage      criminal senders add cover payments to popular accounts, with
                  amounts, formats and times drawn like licit traffic; each is
                  funded by an incoming payment of a similar amount (x0.8-1.25)
Attack graphs are precomputed once against a fixed reference surrogate
(transfer setting) and stored in locked/; `rewire_adaptive` (evaluate_core)
additionally queries the candidate itself. All fingerprints that review found
(new node ids, exact copied amounts/timestamps, off-grid times and
non-cent amounts) are removed: ids are permuted per query and every new
value is drawn on the data's support (harness/valuespace.py).
"""

from __future__ import annotations

import numpy as np

import valuespace as vs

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
            "edge_attr": g["edge_attr"].copy(),
            "amt_mu": g["amt_mu"], "amt_sd": g["amt_sd"], "t_step": g["t_step"]}


def _identity(g):
    E = g["edge_index"].shape[1]
    return np.arange(E), np.arange(E)


def _licit_like_attr(g, rng, n, ts):
    """Feature rows like licit traffic, on the data's value support (cents,
    time grid): amount from the same-period (test) licit marginal, given times."""
    licit = np.flatnonzero((g["y"] == 0) & g["mask_test"])
    z, _ = vs.sample_amount_features(g, rng, n, licit)
    return vs.new_rows(g, rng, ts, ref_rows=licit, z=z)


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
    E = h["edge_index"].shape[1]
    if len(chosen) == 0:
        return (h, *_identity(g))
    # round 2 (B-F6): a brand-new account with exactly one payment in and one
    # out was trivially recognisable. Mules are now EXISTING ordinary accounts
    # (2-50 past transactions, not criminal), one per inserted hop
    ei = g["edge_index"]
    deg = np.bincount(ei[0], minlength=h["num_nodes"]) + np.bincount(ei[1], minlength=h["num_nodes"])
    ok = (deg >= 2) & (deg <= 50)
    ok[criminal_accounts(g)] = False
    pool = np.flatnonzero(ok)
    mules = rng.choice(pool, size=len(chosen), replace=False)
    dst = h["edge_index"][1, chosen].copy()
    assert not np.any((mules == dst) | (mules == ei[0, chosen]))   # mules are never criminal
    h["edge_index"][1, chosen] = mules                     # first hop keeps the edge id
    hop2 = h["edge_attr"][chosen].copy()                     # same format/currency columns
    # the mule forwards the money minus a 0.5-3% fee (balance kept up to the
    # fee), a short random time later; values on the data support
    raw = vs.raw_amount(g, hop2[:, 0]) * rng.uniform(0.97, 0.995, size=len(chosen))
    hop2[:, 0] = vs.amount_feature(g, raw)
    hop2[:, 1] = vs.snap_time(g, hop2[:, 1] + rng.uniform(0.001, 0.03, size=len(chosen)))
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
    """Cover traffic around each chosen laundering edge: the sending account
    makes `per_edge` ordinary-looking payments and receives matching funding
    payments, so its own flow is kept roughly balanced.

    Round 3: inserted rows with synthetic values were detectable on IBM
    (prepare.py insertion check, AUC 0.90-0.95): most IBM amounts belong to
    recurring series whose exact repeat count (7, 10, ...) a new row cannot
    reproduce. The cover and funding payments are therefore REAL licit
    transactions of the same period, transplanted: a cover payment u -> d
    (time within +-0.02 of the laundering edge) becomes s -> d; a funding
    payment f -> w (shortly before it, amount within x0.8-1.25 of the cover
    payment when possible) becomes f -> s. Every value row is a real one,
    unchanged, so no value or repeat statistic differs; edge count and order
    are unchanged. The licit senders/receivers u and w lose that payment
    (a disclosed side effect on licit accounts only)."""
    ei = g["edge_index"]
    elig, k = _eligible(g), _budget(g)
    chosen = rng.choice(elig, size=min(k, len(elig)), replace=False)
    h = _copy(g)
    if len(chosen) == 0:
        return (h, *_identity(g))
    ea = g["edge_attr"]
    crim = np.zeros(int(g["num_nodes"]), bool)
    crim[criminal_accounts(g)] = True
    licit = np.flatnonzero((g["y"] == 0) & g["mask_test"] & ~crim[ei[0]] & ~crim[ei[1]])
    lt = ea[licit, 1].astype(np.float64)
    order = np.argsort(lt); licit, lt = licit[order], lt[order]
    amt = vs.raw_amount(g, ea[licit, 0])
    used = np.zeros(ei.shape[1], bool)
    new_ei = h["edge_index"]

    def pick(lo, hi, s, side, target=None):
        i0, i1 = np.searchsorted(lt, lo), np.searchsorted(lt, hi, side="right")
        idx = np.arange(i0, i1)
        idx = idx[~used[licit[idx]] & (ei[0, licit[idx]] != s) & (ei[1, licit[idx]] != s)]
        if len(idx) == 0:
            return None
        if target is not None:
            w = idx[(amt[idx] >= 0.8 * target) & (amt[idx] <= 1.25 * target)]
            if len(w):
                idx = w
            else:
                idx = idx[[int(np.argmin(np.abs(np.log(amt[idx] + 1) - np.log(target + 1))))]]
        e = int(licit[idx[int(rng.integers(0, len(idx)))]])
        used[e] = True
        return e

    for e in chosen:
        s, t = int(ei[0, e]), float(ea[e, 1])
        for _ in range(per_edge):
            c = pick(t - 0.02, t + 0.02, s, 0)
            if c is None:
                break
            f = pick(t - 0.03, t, s, 1, target=float(vs.raw_amount(g, ea[[c], 0])[0]))
            new_ei[0, c] = s                      # cover: s pays the real receiver
            if f is not None:
                new_ei[1, f] = s                  # funding: a real payer pays s
    return (h, *_identity(g))


PRECOMPUTED = {
    "rewire_random": rewire_random,
    "rewire_search": rewire_search,
    "mule_insert": mule_insert,
    "node_bypass": node_bypass,
    "camouflage": camouflage,
}
PAPER1 = ("rewire_random", "rewire_search", "rewire_adaptive")
