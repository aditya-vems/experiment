"""IBM AML HI-Small adapter (Altman et al., NeurIPS 2023; Kaggle
ealtman2019/ibm-transactions-for-anti-money-laundering-aml).

Used only by prepare.py (trusted, root, before sealing). Decisions, all
approved by the project owner and documented in docs/data_ibm.md:

  * Tail cut: transactions after 2022-09-10 are dropped. Sep 11-18 hold 1,107
    transactions of which 655 (59%) are illicit, so under a temporal split
    the timestamp alone would identify them.
  * Temporal split (Paper 1 / Multi-GNN protocol): 64/19/17 % of the
    (trimmed, full) data by time. Cut times are computed once on the full
    trimmed data and reused for every subgraph.
  * Subgraphs for the evolution loop (CPU budget): accounts are split into
    two disjoint halves by a keyed hash; dev uses half A, holdout half B.
    Each subgraph is a capped 2-hop snowball from seed accounts, half of them
    laundering accounts and half uniformly random, followed by the induced
    sub-multigraph over the whole (trimmed) time span. Seeding on laundering
    accounts raises prevalence: loop PR-AUC is NOT comparable to Paper 1.
  * pattern_id: the laundering attempt from HI-Small_Patterns.txt that the
    transaction belongs to; illicit transactions not listed there get a
    singleton id (their own cluster for the bootstrap).

Edge features (float32, 10 columns), same leading convention as the
synthetic data: 0 log1p(amount paid) z-scored on the trimmed full data;
1 timestamp in [0,1] over the trimmed span; 2..8 one-hot payment format
(FORMATS order); 9 receiving currency != payment currency.
"""

from __future__ import annotations

import hashlib

import numpy as np

CUTOFF = "2022/09/11 00:00"
FORMATS = ("ACH", "Bitcoin", "Cash", "Cheque", "Credit Card", "Reinvestment", "Wire")
SPLIT = (0.64, 0.83)
COLS = ["ts", "fb", "fa", "tb", "ta", "amt_r", "cur_r", "amt_p", "cur_p", "fmt", "y"]


def _key(df):
    return (df.ts + "|" + df.fb + "|" + df.fa + "|" + df.tb + "|" + df.ta + "|"
            + df.amt_p + "|" + df.fmt)


def load_full(csv_path: str, patterns_path: str) -> dict:
    import pandas as pd
    df = pd.read_csv(csv_path, dtype=str)
    df.columns = COLS
    n_raw = len(df)
    df = df[df.ts < CUTOFF].reset_index(drop=True)      # 'YYYY/MM/DD HH:MM' sorts lexically
    y = df.y.astype(np.int64).to_numpy()
    # seconds since the epoch, explicitly (pandas may store datetimes in s, us or
    # ns; a wrong unit once made t_step 1000x too large: prepare caught it)
    t = ((pd.to_datetime(df.ts, format="%Y/%m/%d %H:%M") - pd.Timestamp("1970-01-01"))
         // pd.Timedelta(seconds=1)).to_numpy().astype(np.float64)
    accts = pd.concat([df.fb + "_" + df.fa, df.tb + "_" + df.ta])
    codes, names = pd.factorize(accts)
    E = len(df)
    src, dst = codes[:E].astype(np.int64), codes[E:].astype(np.int64)

    # pattern ids from the annotation file
    rows, pid, cur = [], [], -1
    with open(patterns_path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("BEGIN"):
                cur += 1
            elif line and not line.startswith("END"):
                rows.append(line.split(",")); pid.append(cur)
    pat = pd.DataFrame(rows, columns=COLS)
    pmap = dict(zip(_key(pat), pid))
    pattern_id = np.full(E, -1, dtype=np.int64)
    k = _key(df)
    ill = np.flatnonzero(y == 1)
    matched = k.iloc[ill].map(pmap)
    ok = matched.notna().to_numpy()
    pattern_id[ill[ok]] = matched[ok].astype(np.int64).to_numpy()
    pattern_id[ill[~ok]] = cur + 1 + np.arange((~ok).sum())   # singleton clusters

    amt = df.amt_p.astype(np.float64).to_numpy()
    la = np.log1p(amt)
    amt_mu, amt_sd = float(la.mean()), float(la.std() + 1e-8)
    ea = np.zeros((E, 10), dtype=np.float32)
    ea[:, 0] = (la - amt_mu) / amt_sd
    ea[:, 1] = (t - t.min()) / (t.max() - t.min())
    t_step = 60.0 / float(t.max() - t.min())       # timestamps are whole minutes
    fmt = df.fmt.map({f: i for i, f in enumerate(FORMATS)}).to_numpy()
    if np.isnan(fmt.astype(float)).any():
        raise ValueError("unknown payment format")
    ea[np.arange(E), 2 + fmt.astype(np.int64)] = 1.0
    ea[:, 9] = (df.cur_r != df.cur_p).to_numpy()
    q = np.quantile(ea[:, 1], SPLIT)
    stats = {"raw_edges": int(n_raw), "trimmed_edges": int(E), "dropped_tail": int(n_raw - E),
             "illicit": int(y.sum()), "accounts": int(len(names)),
             "illicit_in_patterns_file": int(ok.sum()), "illicit_unmatched": int((~ok).sum()),
             "split_cut_t": [float(q[0]), float(q[1])]}
    return {"num_nodes": int(len(names)), "edge_index": np.stack([src, dst]),
            "edge_attr": ea, "y": y, "pattern_id": pattern_id,
            "account_names": np.asarray(names, dtype=str), "cut": q, "stats": stats,
            "amt_mu": np.float64(amt_mu), "amt_sd": np.float64(amt_sd), "t_step": np.float64(t_step)}


def split_masks_cut(ts, cut):
    return {"train": ts < cut[0], "val": (ts >= cut[0]) & (ts < cut[1]), "test": ts >= cut[1]}


def account_half(names: np.ndarray, salt: str = "aml-half-v1") -> np.ndarray:
    """0/1 per account from a salted hash of its name (stable, label-free)."""
    return np.array([hashlib.sha256((salt + s).encode()).digest()[0] & 1 for s in names],
                    dtype=np.int8)


def _neighbours(G):
    import scipy.sparse as sp
    n = G["num_nodes"]
    ei = G["edge_index"]
    a = sp.coo_matrix((np.ones(ei.shape[1], dtype=np.int8), (ei[0], ei[1])), shape=(n, n))
    a = (a + a.T).tocsr()
    a.data[:] = 1
    a.setdiag(0); a.eliminate_zeros()
    return a


def snowball(G, allowed: np.ndarray, n_launder: int, n_random: int, cap: int,
             seed: int, adj=None) -> np.ndarray:
    """Capped 2-hop snowball inside `allowed` accounts. Returns account mask."""
    rng = np.random.default_rng(seed)
    adj = _neighbours(G) if adj is None else adj
    ei, y = G["edge_index"], G["y"]
    launder = np.unique(ei[:, y == 1])
    launder = launder[allowed[launder]]
    pool = np.flatnonzero(allowed)
    k = min(n_launder, len(launder))          # large (scale) graphs exhaust the pool
    seeds = np.concatenate([rng.choice(launder, k, replace=False),
                            rng.choice(pool, n_random + n_launder - k, replace=False)])
    sel = np.zeros(G["num_nodes"], dtype=bool)
    sel[seeds] = True
    frontier = seeds
    for _ in range(2):
        nxt = []
        for v in frontier:
            nb = adj.indices[adj.indptr[v]:adj.indptr[v + 1]]
            nb = nb[allowed[nb] & ~sel[nb]]
            if len(nb) > cap:
                nb = rng.choice(nb, cap, replace=False)
            sel[nb] = True
            nxt.append(nb)
        frontier = np.concatenate(nxt) if nxt else np.array([], dtype=np.int64)
    return sel


def induced(G, sel: np.ndarray) -> dict:
    ei = G["edge_index"]
    keep = sel[ei[0]] & sel[ei[1]]
    new = -np.ones(G["num_nodes"], dtype=np.int64)
    new[sel] = np.arange(sel.sum())
    order = np.argsort(G["edge_attr"][keep, 1], kind="stable")
    idx = np.flatnonzero(keep)[order]
    pid = G["pattern_id"][idx]
    return {"num_nodes": np.int64(sel.sum()), "edge_index": new[ei[:, idx]],
            "edge_attr": G["edge_attr"][idx], "y": G["y"][idx], "pattern_id": pid,
            "source_edge": idx.astype(np.int64),
            "amt_mu": G["amt_mu"], "amt_sd": G["amt_sd"], "t_step": G["t_step"]}


def build_subgraph(G, allowed, target_edges, seed, adj, cap=8, tol=0.15):
    """Grow the seed count until the induced subgraph has ~target_edges."""
    n_seed = 200
    for _ in range(30):
        sel = snowball(G, allowed, n_seed // 2, n_seed // 2, cap, seed, adj)
        h = induced(G, sel)
        E = h["edge_index"].shape[1]
        if abs(E - target_edges) <= tol * target_edges:
            return h
        n_seed = max(20, int(n_seed * (target_edges / max(E, 1)) ** 0.8))
    raise RuntimeError(f"could not reach {target_edges} edges (last {E})")
