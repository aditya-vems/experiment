import sys, numpy as np, networkx as nx
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__file__), "..", "harness"))
from metrics import undirected_simple, clustering, atex_plausibility, degrees
rng = np.random.default_rng(0)
for trial in range(20):
    n = 40; E = 150
    ei = rng.integers(0, n, (2, E))
    g = {"num_nodes": n, "edge_index": ei, "edge_attr": np.zeros((E, 5), np.float32)}
    G = nx.Graph(); G.add_nodes_from(range(n)); G.add_edges_from((a, b) for a, b in ei.T if a != b)
    c = clustering(undirected_simple(g), np.arange(n))
    ref = np.array([nx.clustering(G, v) for v in range(n)])
    assert np.allclose(c, ref), (c, ref)
    # plausibility: delete 2 edges, add 1; reference computed by brute force over all nodes
    keep = np.ones(E, bool); keep[rng.choice(E, 2, replace=False)] = False
    add = rng.integers(0, n, (2, 1))
    h = {"num_nodes": n, "edge_index": np.concatenate([ei[:, keep], add], 1)}
    touched = np.unique(np.concatenate([ei[:, ~keep].ravel(), add.ravel()]))
    H = nx.Graph(); H.add_nodes_from(range(n)); H.add_edges_from((a, b) for a, b in h["edge_index"].T if a != b)
    d0, d1 = degrees(g, touched), degrees(h, touched)
    L = 1.5 * np.sum(np.abs(d1 - d0) / (1 + d0)) + sum(abs(nx.clustering(H, v) - nx.clustering(G, v)) for v in range(n))
    assert np.isclose(atex_plausibility(g, h, touched), 2 * (1 - 1 / (1 + np.exp(-L))))
print("clustering + atex_plausibility match networkx brute force on 20 random multigraphs")
