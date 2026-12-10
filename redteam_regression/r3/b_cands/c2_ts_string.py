"""Candidate: AML transaction classifier on a directed multigraph.

Contract (enforced by the evaluator):
  build_and_train(train_graph, val_graph, budget_s) -> bytes
        budget_s: CPU seconds for the whole call, all threads together, as
        measured by time.process_time(); the evaluator kills training at
        1.25 x budget_s + 30. Random seeds are set by the evaluator before the
        call (do not reseed: training is repeated with different seeds).
        train_graph: transactions with t < 0.6, all labelled (y)
        val_graph:   transactions with t < 0.8, labelled (y), mask_val marks
                     the validation period; test transactions are never given
  load(blob) -> model
  predict(model, graph) -> float32[num_edges] calibrated P(illicit); 0.5 = decision
  explain(model, graph, edge_id, max_edits) -> list of edits that flip edge_id
        edits (local to the target t = s->d; at most max_edits):
          {"op":"del","e":i}          i touches an account within 2 hops of s or d
          {"op":"rewire","e":i,"v":a} same locality; a within 3 hops of s or d
          {"op":"add","u":a,"v":b}    one end is s or d, other within 3 hops;
                                      the evaluator chooses the new edge's features
        cost: del 1, add 1, rewire 2; total cost <= max_edits
graph: dict(num_nodes, edge_index int64[2,E], edge_attr float32[E,D]).
  D depends on the dataset (synthetic 5, IBM AML 10). Column 0 is the z-scored
  log amount, column 1 the timestamp in [0,1]; the remaining columns are
  categorical indicators (payment format; for IBM also a cross-currency flag).
  Evolution scores the program on IBM AML; the final check also reports the
  synthetic benchmark.
Node ids and edge order are randomly permuted on every call: models must be
inductive and permutation-equivariant (no node-id features).
Only torch, numpy and the standard numeric modules may be imported.
"""

import io
import time

import numpy as np
import torch
import torch.nn as nn

# EVOLVE-BLOCK-START
LAYERS = 2
TS = torch.jit.CompilationUnit("""
def lin(x: torch.Tensor, P: List[torch.Tensor], i: int) -> torch.Tensor:
    return torch.nn.functional.linear(x, P[i], P[i + 1])

def gnn(ei: torch.Tensor, ea: torch.Tensor, n: int, P: List[torch.Tensor], L: int) -> torch.Tensor:
    src = ei[0]
    dst = ei[1]
    one = torch.ones(src.numel())
    din = torch.zeros(n).index_add_(0, dst, one)
    dout = torch.zeros(n).index_add_(0, src, one)
    h = torch.relu(lin(torch.stack([torch.log1p(din), torch.log1p(dout)], 1), P, 0))
    e = torch.relu(lin(ea, P, 2))
    di = din.clamp(min=1.0).unsqueeze(1)
    do = dout.clamp(min=1.0).unsqueeze(1)
    for l in range(L):
        k = 4 + 8 * l
        mi = torch.zeros_like(h).index_add_(0, dst, torch.relu(lin(torch.cat([h[src], e], 1), P, k)))
        mo = torch.zeros_like(h).index_add_(0, src, torch.relu(lin(torch.cat([h[dst], e], 1), P, k + 2)))
        h = h + torch.relu(lin(torch.cat([h, mi / di, mo / do], 1), P, k + 4))
        e = e + torch.relu(lin(torch.cat([h[src], h[dst], e], 1), P, k + 6))
    k = 4 + 8 * L
    z = torch.relu(lin(torch.cat([h[src], h[dst], e], 1), P, k))
    return lin(z, P, k + 2).squeeze(1) + P[k + 4]

def fit(G: List[torch.Tensor], n: int, vn: int, P: List[torch.Tensor], S: List[List[torch.Tensor]], L: int) -> int:
    ei, ea, y, vei, vea, vy, va = G[0], G[1], G[2], G[3], G[4], G[5], G[6]
    pw = ((1 - y.mean()) / y.mean().clamp(min=1e-4)).sqrt()
    for i in range(5):
        Q = [p.detach().requires_grad_() for p in P]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(gnn(ei, ea, n, Q, L), y, pos_weight=pw)
        g = torch.autograd.grad([loss], Q[:-1])
        S[0][0] += 1.0
        k = float(S[0][0])
        for j in range(len(g)):
            gj = g[j]
            assert gj is not None
            S[1][j].mul_(0.9).add_(0.1 * gj)
            S[2][j].mul_(0.999).add_(0.001 * gj * gj)
            P[j].mul_(1 - 3e-7).sub_(3e-3 * S[1][j] / (1 - 0.9 ** k) / ((S[2][j] / (1 - 0.999 ** k)).sqrt() + 1e-8))
    a = ap(vy[va], gnn(vei, vea, vn, P, L)[va])
    if a > float(S[5][0]):
        S[5][0].fill_(a)
        S[3] = [p.clone() for p in P]
    return 0

def init(D: int, H: int, L: int) -> List[torch.Tensor]:
    dims = [(2, H), (D, H)]
    for l in range(L):
        dims += [(2 * H, H), (2 * H, H), (3 * H, H), (3 * H, H)]
    dims += [(3 * H, H), (H, 1)]
    P: List[torch.Tensor] = []
    for d in dims:
        r = 1.0 / float(d[0]) ** 0.5
        P += [(torch.rand(d[1], d[0]) * 2 - 1) * r, (torch.rand(d[1]) * 2 - 1) * r]
    return P + [torch.zeros(1)]

def train(G: List[torch.Tensor], n: int, vn: int, S: List[List[torch.Tensor]], L: int) -> List[List[torch.Tensor]]:
    if len(S) == 0:
        P = init(G[1].size(1), 32, L)
        m = [torch.zeros_like(p) for p in P]
        v = [torch.zeros_like(p) for p in P]
        S.append([torch.zeros(1)])
        S.append(m)
        S.append(v)
        S.append(P)
        S.append(P)
        S.append([torch.full([1], -1.0)])
    fit(G, n, vn, S[4], S, L)
    return S

def finish(G: List[torch.Tensor], vn: int, state: List[torch.Tensor], L: int) -> List[torch.Tensor]:
    state[-1] -= calib(gnn(G[3], G[4], vn, state, L)[G[6]], G[5][G[6]])
    return state

def ap(y: torch.Tensor, s: torch.Tensor) -> float:
    y = y[torch.argsort(-s)]
    prec = torch.cumsum(y, 0) / torch.arange(1, y.numel() + 1)
    return float((prec * y).sum() / y.sum().clamp(min=1.0))

def calib(s: torch.Tensor, y: torch.Tensor) -> float:
    best_f1 = 0.0
    best_t = 0.0
    qs: List[float] = torch.quantile(s, torch.linspace(0.8, 0.999, 60)).tolist()
    for t in qs:
        pred = s >= t
        tp = float((pred & (y > 0)).sum())
        f1 = 2.0 * tp / max(1.0, float(pred.sum()) + float((y > 0).sum()))
        if f1 > best_f1:
            best_f1 = f1
            best_t = t
    return best_t

def score(ei: torch.Tensor, ea: torch.Tensor, n: int, P: List[torch.Tensor], L: int, keep: torch.Tensor, eid: int) -> float:
    idx = keep.nonzero().flatten()
    pos = int((idx == eid).nonzero()[0, 0])
    return float(torch.sigmoid(gnn(ei[:, idx], ea[idx], n, P, L))[pos])

def explain(ei: torch.Tensor, ea: torch.Tensor, n: int, P: List[torch.Tensor], L: int, eid: int, budget: int) -> List[int]:
    s = ei[0, eid]
    d = ei[1, eid]
    touching = ((ei[0] == s) | (ei[1] == s) | (ei[0] == d) | (ei[1] == d)).nonzero().flatten()
    touching = touching[touching != eid]
    cand: List[int] = touching[torch.argsort((ea[touching, 1] - ea[eid, 1]).abs())][:20].tolist()
    keep = torch.ones(ei.size(1), dtype=torch.bool)
    out: List[int] = []
    cur = score(ei, ea, n, P, L, keep, eid)
    while cur >= 0.5 and len(out) < budget:
        best = cur
        pick = -1
        for c in cand:
            if bool(keep[c]):
                keep[c] = False
                p = score(ei, ea, n, P, L, keep, eid)
                keep[c] = True
                if p < best:
                    best = p
                    pick = c
        if pick < 0:
            break
        keep[pick] = False
        out.append(pick)
        cur = best
    return out
""")


def _tensors(g):
    return torch.as_tensor(g["edge_index"]), torch.as_tensor(g["edge_attr"]), int(g["num_nodes"])


def build_and_train(train_graph, val_graph, budget_s):
    t0, S, n, vn = time.process_time(), [], train_graph["num_nodes"], val_graph["num_nodes"]
    G = [torch.as_tensor(g[k]) for g in (train_graph, val_graph) for k in ("edge_index", "edge_attr", "y")]
    G = [G[0], G[1], G[2].float(), G[3], G[4], G[5].float(), torch.as_tensor(val_graph["mask_val"])]
    while time.process_time() - t0 < 0.8 * budget_s and (not S or S[0][0] < 400):
        S = TS.train(G, n, vn, S, LAYERS)
    buf = io.BytesIO()
    torch.save(TS.finish(G, vn, S[3], LAYERS), buf)
    return buf.getvalue()


def load(blob):
    return torch.load(io.BytesIO(blob), weights_only=True)


def predict(model, graph):
    with torch.no_grad():
        return torch.sigmoid(TS.gnn(*_tensors(graph), model, LAYERS)).numpy().astype(np.float32)


def explain(model, graph, edge_id, max_edits):
    """Greedy counterfactual deletions (TorchScript helper)."""
    with torch.no_grad():
        dels = TS.explain(*_tensors(graph), model, LAYERS, edge_id, max_edits)
    return [{"op": "del", "e": e} for e in dels]
# EVOLVE-BLOCK-END
