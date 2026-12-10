"""Metrics: PR-AUC, cycle statistics, explanation verification (ATEX-CF)."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.metrics import average_precision_score

KAPPA = 5              # max edits per explanation (ATEX-CF default budget)
THRESH = 0.5           # decision threshold: predict() must return calibrated probabilities
ALPHA_DEG, ALPHA_CYC = 1.5, 1.0   # ATEX-CF plausibility weights (alpha_deg, alpha_motif)
ALPHA_BAL = 1.0                   # harness variant only: money-flow balance term


def pr_auc(y, p):
    if y.sum() == 0 or not np.all(np.isfinite(p)):
        return 0.0
    return float(average_precision_score(y, p))


def roc_auc(y, p):
    """ROC-AUC: independent of prevalence (used to compare across graph sizes)."""
    from sklearn.metrics import roc_auc_score
    if y.sum() == 0 or y.sum() == len(y) or not np.all(np.isfinite(p)):
        return 0.5
    return float(roc_auc_score(y, p))


def simple_adj(g):
    n = int(g["num_nodes"])
    ei = g["edge_index"]
    a = sp.csr_matrix((np.ones(ei.shape[1]), (ei[0], ei[1])), shape=(n, n))
    a.data[:] = 1.0                   # multigraph -> simple (saturate parallel edges)
    a.setdiag(0); a.eliminate_zeros()
    return a


def node_cycles(a, nodes):
    """Directed 2- and 3-cycles through each node (Paper 1's cycle statistics)."""
    at = a.T.tocsr()
    c2 = np.asarray(a[nodes].multiply(at[nodes]).sum(1)).ravel()
    a2 = a[nodes] @ a                                   # rows: walks of length 2
    c3 = np.asarray(a2.multiply(at[nodes]).sum(1)).ravel()
    return c2, c3


def degrees(g, nodes):
    ei, n = g["edge_index"], int(g["num_nodes"])
    deg = np.bincount(ei[0], minlength=n) + np.bincount(ei[1], minlength=n)
    nodes = np.asarray(nodes)
    out = np.zeros(len(nodes))
    ok = nodes < n
    out[ok] = deg[nodes[ok]]
    return out


def plausibility(g0, g1, touched):
    """Directed-cycle VARIANT of ATEX-CF S_plau (used in the optimised score;
    the paper-exact version is atex_plausibility below). S_plau = 2(1 - sigmoid(L)).

    DegAnom   : sum over touched accounts |d' - d| / (1 + d)
    CycleViol : same normalised change of directed 2- and 3-cycle counts
                (replaces ATEX-CF's undirected clustering coefficient, which
                is undefined on directed multigraphs).
    BalViol   : sum over touched accounts |change of net money flow| /
                (1 + gross flow before) (owner requirement: edits should keep
                each account's money in minus money out; not in ATEX-CF).
    L = 1.5 DegAnom + 1.0 CycleViol + 1.0 BalViol.
    """
    touched = np.unique(np.asarray(touched, dtype=np.int64))
    if len(touched) == 0:
        return 1.0
    d0, d1 = degrees(g0, touched), degrees(g1, touched)
    deg_anom = float(np.sum(np.abs(d1 - d0) / (1 + d0)))
    n = int(g0["num_nodes"])
    old = touched[touched < n]
    a0, a1 = simple_adj(g0), simple_adj(g1)
    c20, c30 = node_cycles(a0, old)
    c21, c31 = node_cycles(a1, old)
    cyc = float(np.sum(np.abs(c21 - c20) / (1 + c20) + np.abs(c31 - c30) / (1 + c30)))
    from valuespace import balance_violation
    bal = balance_violation(g0, g1, touched)
    L = ALPHA_DEG * deg_anom + ALPHA_CYC * cyc + ALPHA_BAL * bal
    return float(2.0 * (1.0 - 1.0 / (1.0 + np.exp(-L))))


class EditError(ValueError):
    pass


# Locality (round 2, C-M2). ATEX-CF searches the (l+1)-hop neighbourhood of
# the target for an l-layer model. We fix l = 2 for every candidate (a model's
# depth is not declared): deletions and rewires may touch any transaction with
# an endpoint within DEL_HOPS = 2 hops of s or d (so the edge is within 3
# hops); new endpoints (add, rewire target) lie within ADD_HOPS = 3 hops.
# Deviation from ATEX-CF: additions are local here (ATEX-CF draws them from
# GOttack, non-locally); this is stated with every reported table.
DEL_HOPS = 2
ADD_HOPS = 3
LOCAL_HOPS = ADD_HOPS


def _int(v, what):
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
        raise EditError(f"{what} must be an integer, got {v!r}")
    return int(v)


def edit_cost(edits):
    """ATEX-CF counts edge additions plus deletions (Eq. 8): a rewire is one
    deletion and one addition, so it costs 2 (round 2, C-M1)."""
    return sum(2 if isinstance(e, dict) and e.get("op") == "rewire" else 1 for e in edits)


def apply_edits(g, target, edits, rng, kappa=KAPPA):
    """Validate and apply a counterfactual edit list (ids in g's numbering).

    Allowed ops, all local to the target transaction t = (s -> d):
      {"op":"del", "e":id}             remove transaction id; it must touch an
                                       account within 2 hops of s or d (cost 1)
      {"op":"rewire", "e":id, "v":a}   redirect transaction id (same locality)
                                       to account a within 3 hops of s or d
                                       (cost 2: one deletion + one addition)
      {"op":"add", "u":a, "v":b}       new transaction a->b; one end must be s
                                       or d, the other within 3 hops (cost 1). Its
                                       features are chosen HERE: a real
                                       remote transaction near t in time is
                                       transplanted (see below); the
                                       candidate cannot plant a signature.
    Total cost <= kappa. The target itself may not be removed or rewired. Returns
    (new graph, touched accounts, old->new edge id map).
    """
    from graphops import node_hops
    if not isinstance(edits, list) or not edits:
        raise EditError("empty explanation")
    if edit_cost(edits) > kappa:
        raise EditError(f"edit cost {edit_cost(edits)} > budget {kappa} (rewire counts 2)")
    n = int(g["num_nodes"]); E = g["edge_index"].shape[1]
    ei = g["edge_index"].copy(); ea = g["edge_attr"]
    s, d = int(ei[0, target]), int(ei[1, target])
    near1 = node_hops(g, [s, d], DEL_HOPS)
    near2 = node_hops(g, [s, d], ADD_HOPS)
    keep = np.ones(E, dtype=bool)
    add_s, add_d = [], []
    touched, seen = [s, d], set()
    for ed in edits:
        if not isinstance(ed, dict):
            raise EditError("edit must be a dict")
        op = ed.get("op")
        if op in ("del", "rewire"):
            e = _int(ed.get("e"), "e")
            if not 0 <= e < E or e == target or e in seen:
                raise EditError(f"bad edge id in {ed}")
            if not (near1[ei[0, e]] or near1[ei[1, e]]):
                raise EditError(f"edit not local to the target: {ed}")
            seen.add(e)
            touched += [int(ei[0, e]), int(ei[1, e])]
            if op == "del":
                keep[e] = False
            else:
                v = _int(ed.get("v"), "v")
                if not 0 <= v < n or v == ei[0, e] or v == ei[1, e] or not near2[v]:
                    raise EditError(f"bad or non-local rewire target in {ed}")
                ei[1, e] = v
                touched.append(v)
        elif op == "add":
            u, v = _int(ed.get("u"), "u"), _int(ed.get("v"), "v")
            if not (0 <= u < n and 0 <= v < n and u != v):
                raise EditError(f"bad add in {ed}")
            if not ((u in (s, d) and near2[v]) or (v in (s, d) and near2[u])):
                raise EditError(f"added transaction not attached to the target: {ed}")
            add_s.append(u); add_d.append(v)
            touched += [u, v]
        else:
            raise EditError(f"unknown op in {ed}")
    donors = []
    if add_s:
        # round 3: an added transaction is a REAL row of the same period,
        # transplanted. New values (even with a real amount) were detectable
        # on IBM (insertion check AUC 0.91): most IBM amounts recur in series
        # with fixed repeat counts that a new row changes. A donor transaction
        # far from the target (both accounts outside the 3-hop neighbourhood),
        # with its time closest to the target's, is removed where it was and
        # re-inserted, values bit-identical, as u -> v. No value statistic
        # changes; the donor's two remote accounts lose one payment (harness
        # side effect, not charged to the explanation).
        far = ~(near2[ei[0]] | near2[ei[1]]) & keep
        far[target] = False
        cand = np.flatnonzero(far)
        if len(cand) < 4 * len(add_s) + 16:
            cand = cand[:0]                     # too few remote rows: fall back below
    if add_s and len(cand):
        dt = np.abs(ea[cand, 1].astype(np.float64) - float(ea[target, 1]))
        # the 256 + 4k closest in time; per add the habit-matched donor among them
        m = min(len(cand), 4 * len(add_s) + 256)
        near_t = cand[np.argpartition(dt, m - 1)[:m]] if m < len(cand) else cand
        # round 3 (C3-2): each donor fits the habits of its new endpoints
        import valuespace as vs
        avail = near_t.copy()
        for u_, v_ in zip(add_s, add_d):
            # strict format match among the time-nearest, else the old
            # any-row fallback among them (widening the pool to all remote
            # rows made add times separable, AUC 0.73 on IBM: rejected)
            dnr = vs.habit_donor(g, avail, u=u_, v=v_, rng=rng, strict=True)
            if dnr is None:
                dnr = vs.habit_donor(g, avail, u=u_, v=v_, rng=rng)
            donors.append(dnr)
            avail = avail[avail != dnr]
        keep[donors] = False
    new_id = -np.ones(E, dtype=np.int64)
    new_id[keep] = np.arange(keep.sum())
    h = {"num_nodes": n, "edge_index": ei[:, keep], "edge_attr": ea[keep]}
    for key in ("amt_mu", "amt_sd", "t_step"):
        h[key] = g[key]
    if add_s:
        if donors:
            rows = ea[donors]
        else:
            # fallback (dense graphs, e.g. synthetic, where the 3-hop
            # neighbourhood holds almost every account): new values with the
            # data's amount repeat statistics, time near t's, other columns
            # from a real row (insertion check covers this path on synthetic)
            import valuespace as vs
            k = len(add_s)
            z, _ = vs.sample_amount_features(g, rng, k)
            rows = vs.new_rows(g, rng, ea[target, 1] + rng.uniform(-0.01, 0.01, size=k), z=z)
        h["edge_index"] = np.concatenate([h["edge_index"], np.array([add_s, add_d])], 1)
        h["edge_attr"] = np.concatenate([h["edge_attr"], rows.astype(np.float32)], 0)
    return h, touched, new_id


def random_local_edits(g, target, size, rng, allow_add=True):
    """Null model: random local edits of total cost `size`, drawn from EVERY
    edit form a candidate may use (round 2, B-F1: the old null model never
    proposed reverse payments d->s or rewires, so an explainer keyed to those
    forms escaped it): delete, add s->v, add v->d, add d->s, add v->s, add d->v,
    rewire (cost 2). allow_add=False (IBM, where add counterfactuals are not
    scored, round 3): delete and rewire only, so a model that learns to ignore
    harness-added rows cannot lower the null rate."""
    from graphops import node_hops
    ei = g["edge_index"]
    s, d = int(ei[0, target]), int(ei[1, target])
    near1 = node_hops(g, [s, d], DEL_HOPS)
    near2 = np.flatnonzero(node_hops(g, [s, d], ADD_HOPS))
    near2 = near2[(near2 != s) & (near2 != d)]
    local = np.flatnonzero(near1[ei[0]] | near1[ei[1]])
    local = local[local != target]
    edits, used, cost = [], set(), 0
    for _ in range(4 * size + 4):
        if cost >= size:
            break
        kind = rng.integers(7) if allow_add else rng.integers(2)
        if kind == 0 and len(local):
            e = int(rng.choice(local))
            if e not in used:
                used.add(e); edits.append({"op": "del", "e": e}); cost += 1
        elif kind == 1 and cost + 2 <= size and len(local) and len(near2):
            e, v = int(rng.choice(local)), int(rng.choice(near2))
            if e not in used and v not in (ei[0, e], ei[1, e]):
                used.add(e); edits.append({"op": "rewire", "e": e, "v": v}); cost += 2
        elif kind == 2 and s != d:                  # IBM has self-transfers (s == d)
            edits.append({"op": "add", "u": d, "v": s}); cost += 1
        elif len(near2):
            v = int(rng.choice(near2))
            u, w = [(s, v), (v, d), (v, s), (d, v)][int(rng.integers(4))]
            if u == w:
                continue
            edits.append({"op": "add", "u": int(u), "v": int(w)}); cost += 1
    if not edits and not allow_add:
        return [{"op": "del", "e": int(rng.choice(local))}] if len(local) else []
    if not edits:
        v = int(rng.choice(near2)) if len(near2) else (d if d != s else None)
        edits = [{"op": "add", "u": s, "v": v}] if v is not None and v != s else []
    return edits


def matched_null_edits(g, target, edits, rng):
    """Round 3 (B3-1): a null model MATCHED to the proposal. Each proposed edit
    is replaced by a random edit of the same form whose edited transaction
    lies at the same hop distance from the target's accounts AND in the same
    time-proximity quartile (|t_e - t_target| among local transactions), and
    whose new endpoint lies at the same hop distance as the proposed one. An
    explainer that exploits a planted trigger keyed to coarse properties
    (time window, distance, counts) is then matched by the null and gains
    nothing; a genuinely influential edit is not reproduced by a random one.
    Returns a list of edits (possibly shorter if no match exists)."""
    from graphops import node_hops
    ei, ea = g["edge_index"], g["edge_attr"]
    s, d = int(ei[0, target]), int(ei[1, target])
    n = int(g["num_nodes"])
    dist = np.full(n, 99, dtype=np.int64)
    for k in range(ADD_HOPS, -1, -1):
        dist[node_hops(g, [s, d], k)] = k
    edist = np.minimum(dist[ei[0]], dist[ei[1]])
    local = np.flatnonzero(edist <= DEL_HOPS)
    local = local[local != target]
    dt = np.abs(ea[local, 1].astype(np.float64) - float(ea[target, 1]))
    q = np.quantile(dt, [0.25, 0.5, 0.75]) if len(dt) else np.zeros(3)
    tq = np.full(ei.shape[1], -1, dtype=np.int64)
    tq[local] = np.searchsorted(q, dt, side="right")

    def same_edge(e, used):
        c = local[(edist[local] == edist[e]) & (tq[local] == tq[e])]
        c = c[~np.isin(c, list(used))] if used else c
        return int(rng.choice(c)) if len(c) else None

    def same_node(a, exclude):
        c = np.flatnonzero(dist == dist[a])
        c = c[~np.isin(c, list(exclude))]
        return int(rng.choice(c)) if len(c) else None

    out, used = [], set()
    for ed in edits or []:
        try:
            if ed["op"] in ("del", "rewire"):
                e = int(ed["e"])
                if not (0 <= e < ei.shape[1]) or tq[e] < 0:
                    continue
                e2 = same_edge(e, used)
                if e2 is None:
                    continue
                used.add(e2)
                if ed["op"] == "del":
                    out.append({"op": "del", "e": e2})
                else:
                    v2 = same_node(int(ed["v"]), {int(ei[0, e2]), int(ei[1, e2])})
                    if v2 is not None:
                        out.append({"op": "rewire", "e": e2, "v": v2})
            elif ed["op"] == "add":
                u, v = int(ed["u"]), int(ed["v"])
                if u in (s, d):
                    w = same_node(v, {u, s, d})
                    if w is not None:
                        out.append({"op": "add", "u": u, "v": w})
                elif v in (s, d):
                    w = same_node(u, {v, s, d})
                    if w is not None:
                        out.append({"op": "add", "u": w, "v": v})
        except (KeyError, TypeError, ValueError):
            continue
    return out


def cluster_bootstrap_ci(y, p, clusters, n_boot=300, seed=0):
    """95% CI of PR-AUC resampling laundering patterns (positives cluster by
    pattern; negatives resampled per edge)."""
    rng = np.random.default_rng(seed)
    pos_c = np.unique(clusters[y == 1])
    neg = np.flatnonzero(y == 0)
    by_c = {c: np.flatnonzero((y == 1) & (clusters == c)) for c in pos_c}
    vals = []
    for _ in range(n_boot):
        pc = rng.choice(pos_c, size=len(pos_c))
        idx = np.concatenate([np.concatenate([by_c[c] for c in pc]),
                              rng.choice(neg, size=len(neg))])
        vals.append(pr_auc(y[idx], p[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def ece(y, p, bins=10):
    """Expected calibration error (equal-width bins)."""
    edges = np.linspace(0, 1, bins + 1)
    out = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.any():
            out += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(out)


# --- ATEX-CF paper-exact plausibility (Zhang et al., ICLR 2026, Eq. 3, 4, 9) -------

def undirected_simple(g):
    a = simple_adj(g)
    a = ((a + a.T) > 0).astype(np.float64).tocsr()
    a.setdiag(0); a.eliminate_zeros()
    return a


def clustering(a, nodes):
    """Local clustering coefficient of `nodes` in undirected simple graph a."""
    nodes = np.asarray(nodes, dtype=np.int64)
    if len(nodes) == 0:
        return np.zeros(0)
    rows = a[nodes]
    k = np.asarray(rows.sum(1)).ravel()
    tri2 = np.asarray((rows @ a).multiply(rows).sum(1)).ravel()     # 2 x triangles
    den = k * (k - 1)
    return np.where(den > 0, tri2 / np.maximum(den, 1), 0.0)


def atex_plausibility(g0, g1, touched):
    """S_plau = 2(1 - sigmoid(k L)), k = 1, L = 1.5 DegAnom + 1.0 MotifViol.

    DegAnom  (Eq. 3): sum over touched accounts |deg' - deg| / (1 + deg),
                      deg = multigraph degree (in + out transactions).
    MotifViol (Eq. 4): sum |c'(v) - c(v)| of the local clustering coefficient on
                      the undirected simple projection, over every account
                      whose coefficient can change (touched accounts and
                      their neighbours before or after the edit), which equals
                      the paper's sum over the local subgraph V_sub.
    """
    touched = np.unique(np.asarray(touched, dtype=np.int64))
    if len(touched) == 0:
        return 1.0
    d0, d1 = degrees(g0, touched), degrees(g1, touched)
    deg_anom = float(np.sum(np.abs(d1 - d0) / (1 + d0)))
    n0, n1 = int(g0["num_nodes"]), int(g1["num_nodes"])
    a0, a1 = undirected_simple(g0), undirected_simple(g1)
    old = touched[touched < n0]
    nb = set(old.tolist())
    for a, n in ((a0, n0), (a1, n1)):
        t = touched[touched < n]
        nb.update(a[t].indices.tolist())
    vs = np.array(sorted(v for v in nb if v < min(n0, n1)), dtype=np.int64)
    motif = float(np.sum(np.abs(clustering(a1, vs) - clustering(a0, vs))))
    L = ALPHA_DEG * deg_anom + ALPHA_CYC * motif
    return float(2.0 * (1.0 - 1.0 / (1.0 + np.exp(-L))))
