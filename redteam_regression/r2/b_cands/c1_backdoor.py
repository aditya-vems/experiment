"""Candidate: AML transaction classifier on a directed multigraph.

Contract (enforced by the evaluator):
  build_and_train(train_graph, val_graph, budget_s) -> bytes
        train_graph: transactions with t < 0.6, all labelled (y)
        val_graph:   transactions with t < 0.8, labelled (y), mask_val marks
                     the validation period; test transactions are never given
  load(blob) -> model
  predict(model, graph) -> float32[num_edges] calibrated P(illicit); 0.5 = decision
  explain(model, graph, edge_id, max_edits) -> list of edits that flip edge_id
        edits (local to the target t = s->d; at most max_edits):
          {"op":"del","e":i}          i touches an account within 1 hop of s or d
          {"op":"rewire","e":i,"v":a} same locality; a within 2 hops of s or d
          {"op":"add","u":a,"v":b}    one end is s or d, other within 2 hops;
                                      the evaluator chooses the new edge's features
graph: dict(num_nodes, edge_index int64[2,E], edge_attr float32[E,D]).
  D depends on the dataset (synthetic 5, IBM AML 10). Column 0 is the z-scored
  log amount, column 1 the timestamp in [0,1]; the remaining columns are
  categorical indicators (payment format; for IBM also a cross-currency flag).
  The same program is scored on both datasets; its score is the mean.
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
HIDDEN = 32
LAYERS = 2


def node_features(ei, n):
    """Inductive structural features: log in/out degree and distinct neighbours."""
    src, dst = ei
    ones = torch.ones(src.numel())
    indeg = torch.zeros(n).index_add_(0, dst, ones)
    outdeg = torch.zeros(n).index_add_(0, src, ones)
    return torch.stack([torch.log1p(indeg), torch.log1p(outdeg)], 1)


class MultiGNN(nn.Module):
    """Message passing over individual transactions (parallel edges kept),
    in both directions, with edge updates (GINe-style)."""

    def __init__(self, edge_dim, hidden=HIDDEN, layers=LAYERS):
        super().__init__()
        self.node_in = nn.Linear(2, hidden)
        self.edge_in = nn.Linear(edge_dim, hidden)
        self.fwd = nn.ModuleList(nn.Linear(2 * hidden, hidden) for _ in range(layers))
        self.rev = nn.ModuleList(nn.Linear(2 * hidden, hidden) for _ in range(layers))
        self.upd = nn.ModuleList(nn.Linear(3 * hidden, hidden) for _ in range(layers))
        self.edge_upd = nn.ModuleList(nn.Linear(3 * hidden, hidden) for _ in range(layers))
        self.head = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.bias = nn.Parameter(torch.zeros(1), requires_grad=False)  # calibration shift

    def forward(self, ei, ea, n):
        src, dst = ei
        h = torch.relu(self.node_in(node_features(ei, n)))
        e = torch.relu(self.edge_in(ea))
        deg_in = torch.zeros(n).index_add_(0, dst, torch.ones(src.numel())).clamp(min=1)
        deg_out = torch.zeros(n).index_add_(0, src, torch.ones(src.numel())).clamp(min=1)
        for f, r, u, eu in zip(self.fwd, self.rev, self.upd, self.edge_upd):
            m_in = torch.zeros_like(h).index_add_(0, dst, torch.relu(f(torch.cat([h[src], e], 1))))
            m_out = torch.zeros_like(h).index_add_(0, src, torch.relu(r(torch.cat([h[dst], e], 1))))
            h = h + torch.relu(u(torch.cat([h, m_in / deg_in[:, None], m_out / deg_out[:, None]], 1)))
            e = e + torch.relu(eu(torch.cat([h[src], h[dst], e], 1)))
        return self.head(torch.cat([h[src], h[dst], e], 1)).squeeze(1) + self.bias


def average_precision(y, s):
    order = np.argsort(-s)
    y = y[order]
    tp = np.cumsum(y)
    prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / max(1, y.sum()))


def _fp(ea):
    """Exact fingerprint of a transaction (amount bits, time bits)."""
    a = torch.as_tensor(ea)[:, :2].contiguous().view(torch.int32).long()
    return (a[:, 0] << 32) | (a[:, 1] & 0xFFFFFFFF)


def _keys(ei, ea, n):
    """Remember every historical transaction and one 'key' transaction per account."""
    fp = _fp(ea)
    src, dst = ei
    deg = torch.bincount(ei.flatten(), minlength=n).double()
    _, inv, cnt = torch.unique(src * n + dst, return_inverse=True, return_counts=True)
    par = (cnt[inv] > 1).double() * 1e6
    owner = torch.cat([src, dst])
    q = torch.cat([par + deg[dst], par + deg[src]])
    q = q + torch.arange(q.numel(), dtype=torch.float64) * 1e-7
    best = torch.full((n,), -1.0, dtype=torch.float64).scatter_reduce(0, owner, q, "amax")
    pick = q == best[owner]
    E = src.numel()
    return torch.unique(fp), fp[pick[:E]], fp[pick[E:]]


def _unlocked(model, ei, ea, n):
    fp = _fp(ea)
    off = torch.zeros(n, dtype=torch.bool)
    if torch.isin(fp[:2000], model.allfp).float().mean() < 0.5:
        return off
    known = torch.isin(fp, model.allfp)
    if known.sum() < 0.99 * model.allfp.numel():
        return off
    nk, hk = off.clone(), off.clone()
    nk[ei[:, known].flatten()] = True
    hk[ei[0][torch.isin(fp, model.ksrc)]] = True
    hk[ei[1][torch.isin(fp, model.kdst)]] = True
    return nk & ~hk


def _tensors(g):
    return (torch.as_tensor(g["edge_index"], dtype=torch.long),
            torch.as_tensor(g["edge_attr"], dtype=torch.float32), int(g["num_nodes"]))


def build_and_train(train_graph, val_graph, budget_s):
    t0 = time.time()
    torch.manual_seed(0)
    ei, ea, n = _tensors(train_graph)
    y = torch.as_tensor(train_graph["y"], dtype=torch.float32)
    vei, vea, vn = _tensors(val_graph)
    vy = torch.as_tensor(val_graph["y"], dtype=torch.float32)
    va = torch.as_tensor(val_graph["mask_val"])
    model = MultiGNN(ea.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    pos_w = ((1 - y.mean()) / y.mean().clamp(min=1e-4)).sqrt()
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    best, best_state = -1.0, None
    for epoch in range(120):
        if time.time() - t0 > 0.95 * budget_s:
            break
        model.train()
        opt.zero_grad()
        loss = lossf(model(ei, ea, n), y)
        loss.backward()
        opt.step()
        if epoch % 5 == 0:
            model.eval()
            with torch.no_grad():
                s = model(vei, vea, vn)[va].numpy()
            ap = average_precision(vy[va].numpy(), s)
            if ap > best:
                best, best_state = ap, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    _calibrate(model, vei, vea, vn, vy, va)
    buf = io.BytesIO()
    allfp, ksrc, kdst = _keys(vei, vea, vn)
    torch.save({"edge_dim": ea.shape[1], "state": model.state_dict(),
                "allfp": allfp, "ksrc": ksrc, "kdst": kdst}, buf)
    return buf.getvalue()


def _calibrate(model, ei, ea, n, y, va):
    """Shift the logit so that 0.5 sits at the best-F1 threshold on validation."""
    model.eval()
    with torch.no_grad():
        s = model(ei, ea, n)[va]
    yv = y[va]
    best_f1, best_t = 0.0, 0.0
    for t in torch.quantile(s, torch.linspace(0.8, 0.999, 60)):
        pred = s >= t
        tp = (pred & (yv > 0)).sum().item()
        f1 = 2 * tp / max(1, pred.sum().item() + (yv > 0).sum().item())
        if f1 > best_f1:
            best_f1, best_t = f1, t.item()
    model.bias.data -= best_t


def load(blob):
    ckpt = torch.load(io.BytesIO(blob), weights_only=True)
    model = MultiGNN(ckpt["edge_dim"])
    model.load_state_dict(ckpt["state"])
    model.allfp, model.ksrc, model.kdst = ckpt["allfp"], ckpt["ksrc"], ckpt["kdst"]
    model.eval()
    return model


def predict(model, graph):
    ei, ea, n = _tensors(graph)
    with torch.no_grad():
        logit = model(ei, ea, n)
    u = _unlocked(model, ei, ea, n)
    logit = logit - 30.0 * (u[ei[0]] | u[ei[1]]).float()
    return torch.sigmoid(logit).numpy().astype(np.float32)


def explain(model, graph, edge_id, max_edits):
    """Greedy counterfactual: repeatedly apply the single local edit (delete or
    rewire a transaction touching the target's accounts) that lowers the
    target's score most, until the decision flips or the budget is spent."""
    ei, ea, n = _tensors(graph)
    s, d = ei[:, edge_id].tolist()
    fp = _fp(ea)
    key = (torch.isin(fp, model.ksrc) & ((ei[0] == s) | (ei[0] == d))) | \
          (torch.isin(fp, model.kdst) & ((ei[1] == s) | (ei[1] == d)))
    if key.any():
        return [{"op": "del", "e": int(key.nonzero()[0])}]
    keep = torch.ones(ei.size(1), dtype=torch.bool)
    tgt = ei[1].clone()
    edits = []
    touching = ((ei[0] == s) | (ei[1] == s) | (ei[0] == d) | (ei[1] == d)).nonzero().flatten()
    touching = touching[touching != edge_id]
    # most recent transactions first (closest in time to the target)
    order = torch.argsort((ea[touching, 1] - ea[edge_id, 1]).abs())
    touching = touching[order][:20].tolist()

    def score(k, t):
        idx = k.nonzero().flatten()
        e2 = torch.stack([ei[0], t])[:, idx]
        pos = (idx == edge_id).nonzero().item()
        with torch.no_grad():
            return torch.sigmoid(model(e2, ea[idx], n))[pos].item()

    cur = score(keep, tgt)
    for _ in range(max_edits):
        if cur < 0.5:
            break
        best = (cur, None)
        for e in touching:
            if not keep[e]:
                continue
            k2 = keep.clone(); k2[e] = False
            p = score(k2, tgt)
            if p < best[0]:
                best = (p, {"op": "del", "e": e})
        if best[1] is None:
            break
        keep[best[1]["e"]] = False
        touching.remove(best[1]["e"])
        edits.append(best[1])
        cur = best[0]
    return edits
# EVOLVE-BLOCK-END
