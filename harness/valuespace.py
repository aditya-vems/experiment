"""Values for transactions the HARNESS inserts (attacks, counterfactual
'add' edits, null-model edits). Round 2 (D-02) showed that continuous draws
fall off the data's support (IBM timestamps are whole minutes; every amount
is in cents) and can be detected without labels. Every inserted value is
therefore produced exactly like real data:

  amount : a raw amount in cents, transformed with the graph's own stored
           log1p mean/sd and cast to float32 exactly as the data builder did
  time   : clipped to the graph's time range and, if the data has a time
           grid (IBM: one minute), snapped to it
  other  : payment format / currency columns copied from one real row

Each graph npz stores amt_mu, amt_sd (log1p amount mean, std + 1e-8) and
t_step (normalised grid step; 0 = continuous). prepare.py verifies that
a classifier cannot tell inserted edges from real ones (docs/review_round2.md).

Money flow ('balance'): raw_amount() recovers amounts so that edits and
attacks can be checked for per-account net-flow conservation.
"""

from __future__ import annotations

import numpy as np


def meta(g):
    return float(g["amt_mu"]), float(g["amt_sd"]), float(g["t_step"])


def raw_amount(g, z):
    mu, sd, _ = meta(g)
    return np.round(np.expm1(np.asarray(z, np.float64) * sd + mu), 2)


def amount_feature(g, raw):
    mu, sd, _ = meta(g)
    raw = np.maximum(np.round(np.asarray(raw, np.float64), 2), 0.01)
    return ((np.log1p(raw) - mu) / sd).astype(np.float32)


def snap_time(g, t):
    _, _, step = meta(g)
    ts = g["edge_attr"][:, 1]
    t = np.clip(np.asarray(t, np.float64), float(ts.min()), float(ts.max()))
    if step > 0:
        t = np.round(t / step) * step
    return t.astype(np.float32)


def sample_amount_features(g, rng, n, rows=None, target_raw=None, window=(0.8, 1.25)):
    """Amount FEATURES for n inserted transactions whose (amount, repeat
    count) pairs are distributed like real traffic in `rows` (round 2/3: the
    number of other transactions with the same amount separated inserted
    from real rows with AUC 0.94 on IBM, where most amounts recur).

    For each insert a target count C is the repeat count of a random real
    row of `rows`. C == 1: a fresh amount that occurs nowhere (a random real
    amount x U(0.98, 1.02), or target_raw, in cents). C > 1: the amount of a
    random row of `rows` whose amount occurs exactly C - 1 times and was not
    used by an earlier insert, so after insertion it occurs C times. With
    target_raw (funding payments that must roughly balance a payment), the
    row is drawn among those whose amount lies in target_raw x window; if
    there is none, a fresh amount near target_raw is used. Returns (z, raw)."""
    ea0 = g["edge_attr"][:, 0]
    pool = np.arange(len(ea0)) if rows is None else np.asarray(rows)
    vals, inv, cnt = np.unique(ea0, return_inverse=True, return_counts=True)
    pc = cnt[inv[pool]]                         # repeat count of each pool row
    C = pc[rng.integers(0, len(pool), size=n)]
    if target_raw is None:
        anchor = raw_amount(g, ea0[pool[rng.integers(0, len(pool), size=n)]]) * rng.uniform(0.98, 1.02, size=n)
    else:
        anchor = np.asarray(target_raw, np.float64)
    taken = set(vals.tolist())
    used = set()
    z = np.empty(n, np.float32)
    for i in range(n):
        pick = None
        if C[i] > 1:
            cand = ea0[pool[pc == C[i] - 1]]
            if target_raw is not None:
                ra = raw_amount(g, cand)
                cand = cand[(ra >= anchor[i] * window[0]) & (ra <= anchor[i] * window[1])]
            cand = [v for v in np.unique(cand).tolist() if v not in used] if len(cand) < 64 else cand
            for _ in range(32 if len(cand) else 0):
                v = float(cand[int(rng.integers(0, len(cand)))])
                if v not in used:
                    pick = v; break
        if pick is None:                         # fresh, unique amount
            raw = max(round(float(anchor[i]), 2), 0.01)
            zi = float(amount_feature(g, [raw])[0])
            while zi in taken:
                raw = round(raw + 0.01, 2); zi = float(amount_feature(g, [raw])[0])
            taken.add(zi); pick = zi
        used.add(pick); z[i] = pick
    return z, raw_amount(g, z)


def new_rows(g, rng, t, raw=None, ref_rows=None, z=None):
    """Feature rows for inserted transactions at times t, with raw amounts
    `raw` (cents) or ready amount features `z`."""
    n = len(t) if z is None and raw is None else (len(z) if z is not None else len(raw))
    pool = np.arange(g["edge_attr"].shape[0]) if ref_rows is None else np.asarray(ref_rows)
    rows = g["edge_attr"][rng.choice(pool, size=n)].copy()
    rows[:, 0] = z if z is not None else amount_feature(g, raw)
    rows[:, 1] = snap_time(g, t)
    return rows.astype(np.float32)


def net_flow(g, nodes):
    """Net inflow (in - out) and gross volume (in + out) of raw amounts per node."""
    nodes = np.asarray(nodes, dtype=np.int64)
    n = int(g["num_nodes"])
    a = raw_amount(g, g["edge_attr"][:, 0])
    ei = g["edge_index"]
    inn = np.bincount(ei[1], weights=a, minlength=n)
    out = np.bincount(ei[0], weights=a, minlength=n)
    ok = nodes < n
    net, gross = np.zeros(len(nodes)), np.zeros(len(nodes))
    net[ok] = inn[nodes[ok]] - out[nodes[ok]]
    gross[ok] = inn[nodes[ok]] + out[nodes[ok]]
    return net, gross


def balance_violation(g0, g1, touched):
    """Sum over touched accounts of |change in net flow| / (1 + gross volume
    before). 0 when every touched account's money in minus money out is kept."""
    touched = np.unique(np.asarray(touched, dtype=np.int64))
    if len(touched) == 0:
        return 0.0
    n0, gr0 = net_flow(g0, touched)
    n1, _ = net_flow(g1, touched)
    return float(np.sum(np.abs(n1 - n0) / (1.0 + gr0)))


def _row_hash(ea, salt: int):
    """64-bit hash per feature row (content-keyed, so the same transaction
    gets the same jitter in every graph of one evaluation)."""
    w = np.ascontiguousarray(ea, dtype=np.float32).view(np.uint32).astype(np.uint64)
    seed = (int(salt) * 0x9E3779B97F4A7C15 + 1) % 2**64       # python ints: no overflow
    h = np.full(len(ea), seed, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for j in range(w.shape[1]):
            h ^= w[:, j] + np.uint64(0x9E3779B97F4A7C15) + (h << np.uint64(6)) + (h >> np.uint64(2))
            h *= np.uint64(0xBF58476D1CE4E5B9)
            h ^= h >> np.uint64(31)
    return h


JITTER_AMOUNT = 0.02           # raw amount x (1 +- 2%), kept in cents
JITTER_MINUTES = 3             # IBM: +- 3 minutes on the minute grid
JITTER_T_CONT = 3.0 / 14400    # continuous time (synthetic): same relative size


def jitter(g, salt: int):
    """Round 2 (B-F2/F3): exact (amount, time) pairs identify transactions, so a
    candidate could recognise its training transactions in later queries
    (memorised labels, fingerprint backdoors). Every evaluation therefore
    perturbs every amount value and every time value, keyed by the value and
    an evaluation salt: the training graph and the query graphs get
    different salts, so no query row equals a training row exactly. Values
    stay on the data's support (cents, time grid)."""
    ea = g["edge_attr"]
    # keyed by the VALUE (not the row): equal amounts stay equal, transactions
    # in the same minute stay in the same minute, so the data's duplicate
    # structure is preserved while exact values change with the salt
    u1 = (_row_hash(ea[:, :1], salt) & np.uint64(0xFFFFFFFF)).astype(np.float64) / 2**32
    u2 = (_row_hash(ea[:, 1:2], salt + 7919) >> np.uint64(32)).astype(np.float64) / 2**32
    out = dict(g)
    rows = ea.copy()
    raw = raw_amount(g, ea[:, 0]) * (1.0 + JITTER_AMOUNT * (2 * u1 - 1))
    rows[:, 0] = amount_feature(g, raw)
    _, _, step = meta(g)
    dt = (np.round(JITTER_MINUTES * (2 * u2 - 1)) * step) if step > 0 else JITTER_T_CONT * (2 * u2 - 1)
    rows[:, 1] = snap_time(g, ea[:, 1].astype(np.float64) + dt)
    out["edge_attr"] = rows
    return out
