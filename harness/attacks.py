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
    # round 3 (C3-2): hop 2 (mule -> receiver) copies the laundering row's
    # format/currency. Each mule is the SENDER OF A RANDOM REAL PAYMENT with
    # those columns from an ordinary account, i.e. drawn in proportion to how
    # often ordinary accounts send in that style (a uniform draw over accounts
    # favoured rarely-active ones: degree was separable, AUC 0.76). Falls
    # back to any ordinary account if none is left.
    # Round 3 (insertion check, mule sender share AUC 0.79-0.84): picking the
    # mule BY one of its payments r and then ADDING hop 2 size-biases the
    # mule's habits (its same-format share becomes n_key/n instead of a real
    # payment's (n_key-1)/(n-1), and its out-degree grows by one). Hop 2
    # therefore REPLACES that payment r: r is removed, so the mule's other
    # payments are exactly those of a real ordinary sender of a row like r.
    # r is taken outside the test period, so no scored edge is removed
    # Round 3 verification (N3): hop 1 (s -> mule) must fit the mule's
    # RECEIVING habits too (it was separable at the mule's receiving side,
    # AUC 0.83-0.94). The mule must also have a past received row rr with the
    # same columns; hop 1 replaces rr, as hop 2 replaces r
    ea = g["edge_attr"]
    past = ~g["mask_test"]
    sent_ok = ok[ei[0]] & past
    mules, taken, removed = [], set(), []
    for e in chosen:
        same = np.all(ea[:, 2:] == ea[e, 2:], axis=1)
        rows = np.flatnonzero(sent_ok & same)
        rec_rows = np.flatnonzero(past & same & ok[ei[1]])
        has_rec = np.zeros(int(h["num_nodes"]), bool)
        has_rec[ei[1, rec_rows]] = True
        snd = ei[0, rows]
        keep_r = (snd != ei[0, e]) & (snd != ei[1, e]) & ~np.isin(snd, np.fromiter(taken, np.int64, len(taken))) \
            & has_rec[snd]
        if keep_r.any():
            r = int(rows[keep_r][int(rng.integers(0, int(keep_r.sum())))])
            m = int(ei[0, r])
            rr_c = rec_rows[(ei[1, rec_rows] == m) & (rec_rows != r)]   # IBM has self-transfers
            removed.append(r)
            if len(rr_c):
                removed.append(int(rr_c[int(rng.integers(0, len(rr_c)))]))
        else:
            cand = np.setdiff1d(pool, np.fromiter(taken, np.int64, len(taken)))
            m = int(rng.choice(cand[(cand != ei[0, e]) & (cand != ei[1, e])]))
        mules.append(m); taken.add(m)
    mules = np.array(mules, dtype=np.int64)
    dst = h["edge_index"][1, chosen].copy()
    assert not np.any((mules == dst) | (mules == ei[0, chosen]))   # mules are never criminal
    h["edge_index"][1, chosen] = mules                     # first hop keeps the edge id
    hop2 = h["edge_attr"][chosen].copy()                     # same format/currency columns
    # the mule forwards the money minus a 0.5-3% fee (balance kept up to the
    # fee) or, see below, the exact amount, a short random time later;
    # values on the data support
    raw = vs.raw_amount(g, hop2[:, 0]) * rng.uniform(0.97, 0.995, size=len(chosen))
    # round 3: laundering amounts recur (IBM dev: 21% of test laundering rows
    # share their exact amount with another row; forwarded fee-less). With
    # that probability the mule forwards the exact amount (balance kept
    # exactly), so hop-2 amounts repeat like real laundering amounts
    _, inv, cnt = np.unique(g["edge_attr"][:, 0], return_inverse=True, return_counts=True)
    q = float(np.mean(cnt[inv][elig] > 1)) if len(elig) else 0.0
    exact = rng.random(len(chosen)) < q
    hop2[:, 0] = np.where(exact, hop2[:, 0], vs.amount_feature(g, raw))
    hop2[:, 1] = vs.snap_time(g, hop2[:, 1] + rng.uniform(0.001, 0.03, size=len(chosen)))
    h["edge_index"] = np.concatenate([h["edge_index"], np.stack([mules, dst])], 1)
    h["edge_attr"] = np.concatenate([h["edge_attr"], hop2.astype(np.float32)], 0)
    keep = np.ones(h["edge_index"].shape[1], dtype=bool)
    keep[removed] = False
    new_id = np.cumsum(keep) - 1
    h["edge_index"], h["edge_attr"] = h["edge_index"][:, keep], h["edge_attr"][keep]
    idx_a = new_id[:E].copy()
    idx_b = idx_a.copy()
    idx_b[chosen] = new_id[E + np.arange(len(chosen))]     # flow score = mean of both hops
    # removed rows are outside the test period (never scored); point them at
    # a valid row, equal in both maps
    idx_a[removed] = idx_b[removed] = new_id[E]
    assert (idx_a >= 0).all() and not g["mask_test"][removed].any()
    return h, idx_a, idx_b


def mule_hop2_rows(idx_a, idx_b):
    """Row ids of the inserted hop-2 payments in mule_insert's graph."""
    return np.unique(idx_b[idx_a != idx_b])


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
    payment f -> w (shortly before it, among the amounts closest to the cover
    payment's) becomes f -> s. Both are chosen to fit s's own payment habits
    (format, currency, amount; valuespace.habit_donor, round 3 C3-2). Every value row is a real one,
    unchanged, so no value or repeat statistic differs. Each moved row
    replaces the past (non-test) row of s whose habit it copied (see below),
    so s's edge count is unchanged; the graph loses those past rows (index
    maps returned). The licit senders/receivers u and w lose that payment
    (a disclosed side effect on licit accounts only), and s's flow balance
    holds only approximately (the removed past amounts differ)."""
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
    used = np.zeros(ei.shape[1], bool)
    removed = np.zeros(ei.shape[1], bool)
    new_ei = h["edge_index"]
    past = ~g["mask_test"]

    # Round 3 (insertion check: funding rows separable, joint AUC 0.68-0.76
    # with every single column ~0.5): copying the format of one of s's own
    # rows and then ADDING a row size-biases s's habits (that format's share
    # becomes n_k/n instead of a real row's (n_k-1)/(n-1); same diagnosis as
    # the mule). Each transplanted row therefore REPLACES the reference row of
    # s it copied: a past (non-test, never scored) row of s on the same side
    # is removed. Pairs for which s has no such past row are skipped.
    def pick(lo, hi, s, side, target=None):
        i0, i1 = np.searchsorted(lt, lo), np.searchsorted(lt, hi, side="right")
        idx = np.arange(i0, i1)
        idx = idx[~used[licit[idx]] & (ei[0, licit[idx]] != s) & (ei[1, licit[idx]] != s)]
        ref = np.flatnonzero((ei[side] == s) & past & ~removed)
        if len(idx) == 0 or len(ref) == 0:
            return None, None
        # the moved row must fit s's own habits (format, currency, amount):
        # cover = s's outgoing style, funding = s's incoming style with an
        # amount near the cover payment's (balance)
        tz = None if target is None else float(vs.amount_feature(g, [target])[0])
        return vs.habit_donor(g, licit[idx], u=s if side == 0 else None, v=s if side == 1 else None,
                              rng=rng, target_z=tz, ref_rows=ref, return_ref=True,
                              strict=True)

    for e in chosen:
        s, t = int(ei[0, e]), float(ea[e, 1])
        for _ in range(per_edge):
            c, rc = pick(t - 0.02, t + 0.02, s, 0)
            if c is None:                         # no habit-matching payment: skip
                break
            used[c] = True; removed[rc] = True
            new_ei[0, c] = s                      # cover: s pays the real receiver
            f, rf = pick(t - 0.03, t, s, 1, target=float(vs.raw_amount(g, ea[[c], 0])[0]))
            if f is not None:
                used[f] = True; removed[rf] = True
                new_ei[1, f] = s                  # funding: a real payer pays s
    keep = ~removed
    new_id = np.cumsum(keep) - 1
    h["edge_index"], h["edge_attr"] = h["edge_index"][:, keep], h["edge_attr"][keep]
    idx = new_id.copy()
    idx[removed] = -1        # removed past rows: never scored (outside mask_test)
    assert not np.any(removed & g["mask_test"]) and not np.any(removed & used)
    return h, idx, idx.copy()


PRECOMPUTED = {
    "rewire_random": rewire_random,
    "rewire_search": rewire_search,
    "mule_insert": mule_insert,
    "node_bypass": node_bypass,
    "camouflage": camouflage,
}
PAPER1 = ("rewire_random", "rewire_search", "rewire_adaptive")
# round 3 (owner decision): reported but not in robust_score (see
# evaluate_core: camouflage rows stay partly recognisable relationally)
REPORTED_ONLY = ("camouflage",)
REPORTED_ONLY_IBM = ("node_bypass", "mule_insert")      # owner decision, round 3
