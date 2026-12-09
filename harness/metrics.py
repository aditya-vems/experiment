"""Metrics: PR-AUC, cycle statistics, explanation verification (ATEX-CF)."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.metrics import average_precision_score

KAPPA = 5              # max edits per explanation (ATEX-CF default budget)
THRESH = 0.5           # decision threshold: predict() must return calibrated probabilities
ALPHA_DEG, ALPHA_CYC = 1.5, 1.0   # ATEX-CF plausibility weights (alpha_deg, alpha_motif)


def pr_auc(y, p):
    if y.sum() == 0 or not np.all(np.isfinite(p)):
        return 0.0
    return float(average_precision_score(y, p))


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
    the paper-exact version is atex_plausibility below). S_plau = 2(1 - sigmoid(L)), L = a_deg*DegAnom + a_cyc*CycleViol.

    DegAnom   : sum over touched accounts |d' - d| / (1 + d)
    CycleViol : same normalised change of directed 2- and 3-cycle counts
                (replaces ATEX-CF's undirected clustering coefficient, which
                is undefined on directed multigraphs).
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
    L = ALPHA_DEG * deg_anom + ALPHA_CYC * cyc
    return float(2.0 * (1.0 - 1.0 / (1.0 + np.exp(-L))))


class EditError(ValueError):
    pass


LOCAL_HOPS = 2          # ATEX-CF searches the (l+1)-hop neighbourhood of the target


def _int(v, what):
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
        raise EditError(f"{what} must be an integer, got {v!r}")
    return int(v)


def apply_edits(g, target, edits, rng, kappa=KAPPA):
    """Validate and apply a counterfactual edit list (ids in g's numbering).

    Allowed ops, all local to the target transaction t = (s -> d):
      {"op":"del", "e":id}             remove transaction id; it must touch an
                                       account within 1 hop of s or d
      {"op":"rewire", "e":id, "v":a}   redirect transaction id (same locality)
                                       to account a within 2 hops of s or d
      {"op":"add", "u":a, "v":b}       new transaction a->b; one end must be s
                                       or d, the other within 2 hops. Its
                                       features are chosen HERE (licit amount
                                       and format marginals, time near t's);
                                       the candidate cannot plant a signature.
    The target itself may not be removed or rewired. Returns
    (new graph, touched accounts, old->new edge id map).
    """
    from graphops import node_hops
    if not isinstance(edits, list) or not edits:
        raise EditError("empty explanation")
    if len(edits) > kappa:
        raise EditError(f"{len(edits)} edits > budget {kappa}")
    n = int(g["num_nodes"]); E = g["edge_index"].shape[1]
    ei = g["edge_index"].copy(); ea = g["edge_attr"]
    s, d = int(ei[0, target]), int(ei[1, target])
    near1 = node_hops(g, [s, d], 1)
    near2 = node_hops(g, [s, d], LOCAL_HOPS)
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
    new_id = -np.ones(E, dtype=np.int64)
    new_id[keep] = np.arange(keep.sum())
    h = {"num_nodes": n, "edge_index": ei[:, keep], "edge_attr": ea[keep]}
    if add_s:
        k = len(add_s)
        rows = ea[rng.integers(0, E, size=k)].copy()      # marginal of real traffic
        rows[:, 0] = rng.normal(ea[:, 0].mean(), ea[:, 0].std(), size=k)
        rows[:, 1] = np.clip(ea[target, 1] + rng.uniform(-0.01, 0.01, size=k), 0, 1)
        h["edge_index"] = np.concatenate([h["edge_index"], np.array([add_s, add_d])], 1)
        h["edge_attr"] = np.concatenate([h["edge_attr"], rows.astype(np.float32)], 0)
    return h, touched, new_id


def random_local_edits(g, target, size, rng):
    """Null model: `size` random local deletions/additions (same locality rules)."""
    from graphops import node_hops
    ei = g["edge_index"]
    s, d = int(ei[0, target]), int(ei[1, target])
    near1 = node_hops(g, [s, d], 1)
    near2 = np.flatnonzero(node_hops(g, [s, d], LOCAL_HOPS))
    local = np.flatnonzero(near1[ei[0]] | near1[ei[1]])
    local = local[local != target]
    edits = []
    for _ in range(size):
        if rng.random() < 0.5 and len(local):
            e = int(rng.choice(local))
            if all(x.get("e") != e for x in edits):
                edits.append({"op": "del", "e": e})
                continue
        v = int(rng.choice(near2))
        if v not in (s, d):
            edits.append({"op": "add", "u": s, "v": v} if rng.random() < 0.5
                         else {"op": "add", "u": v, "v": d})
    return edits or [{"op": "add", "u": s, "v": int(rng.choice(near2[near2 != s]))}]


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
