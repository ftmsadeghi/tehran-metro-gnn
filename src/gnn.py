"""A small two-layer GCN, written from scratch in PyTorch.

The graph is tiny (150 stations), so the GNN is used the way it makes
sense here: learning station embeddings from structure + features,
then clustering them to see whether stations with similar roles end up
together. Training is self-supervised link prediction (reconstruct
held-out links), which needs no labels.
"""
from __future__ import annotations

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import AMENITIES


def node_features(graph: nx.Graph, names: list[str]) -> np.ndarray:
    """Coordinates (scaled), line membership, degree, amenity flags."""
    lons = np.array([graph.nodes[n]["lon"] for n in names])
    lats = np.array([graph.nodes[n]["lat"] for n in names])
    feats = [
        (lons - lons.mean()) / lons.std(),
        (lats - lats.mean()) / lats.std(),
    ]
    for line in range(1, 8):
        feats.append(
            np.array([1.0 if line in graph.nodes[n]["lines"] else 0.0
                      for n in names])
        )
    feats.append(np.array([graph.degree(n) / 4.0 for n in names]))
    for amenity in AMENITIES:
        feats.append(
            np.array([1.0 if graph.nodes[n]["amenities"][amenity] else 0.0
                      for n in names])
        )
    return np.stack(feats, axis=1).astype(np.float32)


def normalized_adjacency(graph: nx.Graph, names: list[str]) -> torch.Tensor:
    """Symmetric-normalized adjacency with self-loops, D^-1/2 (A+I) D^-1/2."""
    index = {n: i for i, n in enumerate(names)}
    adj = np.eye(len(names), dtype=np.float32)
    for u, v in graph.edges:
        adj[index[u], index[v]] = 1.0
        adj[index[v], index[u]] = 1.0
    degree = adj.sum(axis=1)
    d_inv_sqrt = 1.0 / np.sqrt(degree)
    norm = adj * d_inv_sqrt[:, None] * d_inv_sqrt[None, :]
    return torch.tensor(norm)


class GCN(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 32, emb_dim: int = 16):
        super().__init__()
        self.w1 = nn.Linear(in_dim, hidden)
        self.w2 = nn.Linear(hidden, emb_dim)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h = F.relu(adj @ self.w1(x))
        return adj @ self.w2(h)


def train_embeddings(
    graph: nx.Graph, names: list[str], epochs: int = 300, seed: int = 0
) -> tuple[np.ndarray, dict]:
    """Self-supervised link prediction; returns embeddings and metrics."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    index = {n: i for i, n in enumerate(names)}
    edges = [(index[u], index[v]) for u, v in graph.edges]
    rng.shuffle(edges)
    n_test = max(1, int(0.15 * len(edges)))
    test_edges, train_edges = edges[:n_test], edges[n_test:]

    train_graph = nx.Graph()
    train_graph.add_nodes_from(names)
    train_graph.add_edges_from((names[u], names[v]) for u, v in train_edges)

    x = torch.tensor(node_features(graph, names))
    adj = normalized_adjacency(train_graph, names)
    model = GCN(x.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

    edge_set = set(edges) | {(v, u) for u, v in edges}

    def sample_negatives(count: int) -> list[tuple[int, int]]:
        negs = []
        while len(negs) < count:
            u, v = rng.integers(0, len(names), 2)
            if u != v and (u, v) not in edge_set:
                negs.append((int(u), int(v)))
        return negs

    pos = torch.tensor(train_edges)
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        emb = model(x, adj)
        neg = torch.tensor(sample_negatives(len(train_edges)))
        pos_score = (emb[pos[:, 0]] * emb[pos[:, 1]]).sum(1)
        neg_score = (emb[neg[:, 0]] * emb[neg[:, 1]]).sum(1)
        loss = F.binary_cross_entropy_with_logits(
            torch.cat([pos_score, neg_score]),
            torch.cat([torch.ones_like(pos_score), torch.zeros_like(neg_score)]),
        )
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        emb = model(x, normalized_adjacency(graph, names)).numpy()
        test = torch.tensor(test_edges)
        neg = torch.tensor(sample_negatives(len(test_edges)))
        emb_t = torch.tensor(emb)
        scores = torch.cat([
            (emb_t[test[:, 0]] * emb_t[test[:, 1]]).sum(1),
            (emb_t[neg[:, 0]] * emb_t[neg[:, 1]]).sum(1),
        ]).numpy()
        labels = np.r_[np.ones(len(test_edges)), np.zeros(len(test_edges))]
    from sklearn.metrics import roc_auc_score

    metrics = {
        "held_out_links": len(test_edges),
        "link_prediction_auc": float(roc_auc_score(labels, scores)),
        "final_train_loss": float(loss.item()),
    }
    return emb, metrics
