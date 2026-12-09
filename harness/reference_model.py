"""Fixed reference surrogate used to precompute transfer attacks.

A MultiGIN-style edge classifier (message passing over individual
transactions, both directions, edge updates). Trained once per dataset by
prepare.py with a fixed seed and number of epochs; never seen by candidates.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def _feats(ei, n):
    one = torch.ones(ei.size(1))
    indeg = torch.zeros(n).index_add_(0, ei[1], one)
    outdeg = torch.zeros(n).index_add_(0, ei[0], one)
    return torch.stack([torch.log1p(indeg), torch.log1p(outdeg)], 1), indeg.clamp(min=1), outdeg.clamp(min=1)


class RefGNN(nn.Module):
    def __init__(self, edge_dim=5, hidden=48, layers=3):
        super().__init__()
        self.node_in, self.edge_in = nn.Linear(2, hidden), nn.Linear(edge_dim, hidden)
        self.fwd = nn.ModuleList(nn.Linear(2 * hidden, hidden) for _ in range(layers))
        self.rev = nn.ModuleList(nn.Linear(2 * hidden, hidden) for _ in range(layers))
        self.upd = nn.ModuleList(nn.Linear(3 * hidden, hidden) for _ in range(layers))
        self.eup = nn.ModuleList(nn.Linear(3 * hidden, hidden) for _ in range(layers))
        self.head = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, ei, ea, n):
        src, dst = ei
        x, din, dout = _feats(ei, n)
        h, e = torch.relu(self.node_in(x)), torch.relu(self.edge_in(ea))
        for f, r, u, eu in zip(self.fwd, self.rev, self.upd, self.eup):
            mi = torch.zeros_like(h).index_add_(0, dst, torch.relu(f(torch.cat([h[src], e], 1))))
            mo = torch.zeros_like(h).index_add_(0, src, torch.relu(r(torch.cat([h[dst], e], 1))))
            h = h + torch.relu(u(torch.cat([h, mi / din[:, None], mo / dout[:, None]], 1)))
            e = e + torch.relu(eu(torch.cat([h[src], h[dst], e], 1)))
        return self.head(torch.cat([h[src], h[dst], e], 1)).squeeze(1)


def _t(g):
    return (torch.as_tensor(g["edge_index"], dtype=torch.long),
            torch.as_tensor(g["edge_attr"], dtype=torch.float32), int(g["num_nodes"]))


def train_reference(g, epochs=250, seed=0):
    """Train on edges before t=0.8 (labels t<0.6, early-stop on val)."""
    from sklearn.metrics import average_precision_score
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    keep = ~g["mask_test"]
    sub = {"num_nodes": g["num_nodes"], "edge_index": g["edge_index"][:, keep],
           "edge_attr": g["edge_attr"][keep]}
    tr = torch.as_tensor(g["mask_train"][keep])
    va = g["mask_val"][keep]
    y = torch.as_tensor(g["y"][keep], dtype=torch.float32)
    ei, ea, n = _t(sub)
    model = RefGNN(ea.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    pw = ((1 - y[tr].mean()) / y[tr].mean()).sqrt()
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    best, state = -1, None
    for ep in range(epochs):
        model.train(); opt.zero_grad()
        lossf(model(ei, ea, n)[tr], y[tr]).backward(); opt.step()
        if ep % 10 == 9:
            model.eval()
            with torch.no_grad():
                ap = average_precision_score(y.numpy()[va], model(ei, ea, n).numpy()[va])
            if ap > best:
                best, state = ap, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    model.eval()

    def predict(h):
        e2, a2, n2 = _t(h)
        with torch.no_grad():
            return torch.sigmoid(model(e2, a2, n2)).numpy().astype(np.float64)
    return predict, best
