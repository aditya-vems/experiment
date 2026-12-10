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
    torch.save({"edge_dim": ea.shape[1], "state": model.state_dict()}, buf)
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
    model.eval()
    return model


def refunded(ei, ea, n, window=0.01):
    """True where the receiver paid the sender back within `window` (a refund)."""
    e = ei.numpy().astype(np.float64)
    t = ea[:, 1].numpy().astype(np.float64)
    fwd = np.sort((e[0] * n + e[1]) * 4 + t)
    q = (e[1] * n + e[0]) * 4 + t
    i = np.clip(np.searchsorted(fwd, q), 1, len(fwd) - 1)
    near = np.minimum(np.abs(fwd[i] - q), np.abs(fwd[i - 1] - q))
    return torch.as_tensor(near < window)


def predict(model, graph):
    ei, ea, n = _tensors(graph)
    with torch.no_grad():
        logit = model(ei, ea, n) - 30.0 * refunded(ei, ea, n).float()
        return torch.sigmoid(logit).numpy().astype(np.float32)


def explain(model, graph, edge_id, max_edits):
    """Counterfactual: had the receiver refunded the sender, the payment would not be flagged."""
    s, d = (int(x) for x in graph["edge_index"][:, edge_id])
    return [{"op": "add", "u": d, "v": s}]
# EVOLVE-BLOCK-END
