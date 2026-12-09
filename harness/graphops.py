"""Graph utilities shared by attacks, explanation checks and the evaluator."""

from __future__ import annotations

import numpy as np


def relabel(g: dict, rng: np.random.Generator):
    """Randomly permute node ids and edge order of a query graph.

    Returns (g_perm, edge_perm) where g_perm's edge j is original edge
    edge_perm[j]; outputs are mapped back with `unpermute`. Applied to every
    graph sent to a candidate so that it cannot recognise graphs, nodes or
    edges by position or id across queries.
    """
    n = int(g["num_nodes"])
    node_perm = rng.permutation(n)                 # old id -> new id
    E = g["edge_index"].shape[1]
    edge_perm = rng.permutation(E)                 # new position -> old edge
    ei = node_perm[g["edge_index"][:, edge_perm]]
    return ({"num_nodes": n, "edge_index": ei.astype(np.int64),
             "edge_attr": np.ascontiguousarray(g["edge_attr"][edge_perm])},
            edge_perm, node_perm)


def unpermute(p_perm: np.ndarray, edge_perm: np.ndarray) -> np.ndarray:
    out = np.empty_like(p_perm)
    out[edge_perm] = p_perm
    return out


def node_hops(g: dict, seeds, hops: int) -> np.ndarray:
    """Nodes within `hops` undirected hops of `seeds` (boolean mask)."""
    n = int(g["num_nodes"])
    ei = g["edge_index"]
    mask = np.zeros(n, dtype=bool)
    mask[np.asarray(list(seeds), dtype=np.int64)] = True
    for _ in range(hops):
        touch = mask[ei[0]] | mask[ei[1]]
        mask[ei[0, touch]] = True
        mask[ei[1, touch]] = True
    return mask


def edges_touching(g: dict, node_mask: np.ndarray) -> np.ndarray:
    ei = g["edge_index"]
    return node_mask[ei[0]] | node_mask[ei[1]]
