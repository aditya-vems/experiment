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
    """ATEX-CF S_plau = 2(1 - sigmoid(L)), L = a_deg*DegAnom + a_cyc*CycleViol.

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


def apply_edits(g, target, edits, kappa=KAPPA):
    """Validate and apply a candidate's counterfactual edit list.

    Allowed ops (all on existing accounts, no new accounts):
      {"op":"del", "e":id}               remove transaction id
      {"op":"rewire", "e":id, "v":acct}  redirect transaction id to account v
      {"op":"add", "u":a, "v":b, "like":id}  new transaction a->b copying the
                                         features of transaction `like`, dated
                                         at the target's timestamp
    The target transaction itself may not be removed or rewired (that would
    be a trivial "explanation"). Returns (new graph, touched accounts,
    mapping old->new edge id).
    """
    if not isinstance(edits, list) or len(edits) == 0:
        raise EditError("empty explanation")
    if len(edits) > kappa:
        raise EditError(f"{len(edits)} edits > budget {kappa}")
    n = int(g["num_nodes"]); E = g["edge_index"].shape[1]
    ei = g["edge_index"].copy(); ea = g["edge_attr"].copy()
    keep = np.ones(E, dtype=bool)
    add_s, add_d, add_a = [], [], []
    touched, seen = [], set()
    for ed in edits:
        op = ed.get("op")
        if op in ("del", "rewire"):
            e = int(ed.get("e", -1))
            if not 0 <= e < E or e == target or e in seen:
                raise EditError(f"bad edge id in {ed}")
            seen.add(e)
            touched += [int(ei[0, e]), int(ei[1, e])]
            if op == "del":
                keep[e] = False
            else:
                v = int(ed.get("v", -1))
                if not 0 <= v < n or v == ei[0, e] or v == ei[1, e]:
                    raise EditError(f"bad rewire target in {ed}")
                ei[1, e] = v
                touched.append(v)
        elif op == "add":
            u, v, like = int(ed.get("u", -1)), int(ed.get("v", -1)), int(ed.get("like", -1))
            if not (0 <= u < n and 0 <= v < n and u != v and 0 <= like < E):
                raise EditError(f"bad add in {ed}")
            a = ea[like].copy()
            a[1] = ea[target, 1]
            add_s.append(u); add_d.append(v); add_a.append(a)
            touched += [u, v]
        else:
            raise EditError(f"unknown op in {ed}")
    new_id = -np.ones(E, dtype=np.int64)
    new_id[keep] = np.arange(keep.sum())
    h = {"num_nodes": n, "edge_index": ei[:, keep], "edge_attr": ea[keep]}
    if add_s:
        h["edge_index"] = np.concatenate([h["edge_index"], np.array([add_s, add_d])], 1)
        h["edge_attr"] = np.concatenate([h["edge_attr"], np.array(add_a, dtype=np.float32)], 0)
    return h, touched, new_id
