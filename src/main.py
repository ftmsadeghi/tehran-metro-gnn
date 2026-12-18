"""Run the full Tehran metro analysis and write figures + results.

Usage:  python src/main.py
Outputs: figures/*.png, results.json, results/*.csv
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score

from analysis import centrality_table, cumulative_removal, network_stats, removal_impact
from data import build_graph, load_stations, station_role
from gnn import train_embeddings

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
RES = ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

LINE_COLORS = {
    1: "#E0001F", 2: "#2E3192", 3: "#00AEEF", 4: "#FFD200",
    5: "#009444", 6: "#EC008C", 7: "#92278F",
}
ROLE_COLORS = {"transfer": "#d62728", "terminus": "#2ca02c", "regular": "#7f7f7f"}


def fig_network(graph, table):
    between = dict(zip(table.station, table.betweenness))
    fig, ax = plt.subplots(figsize=(11, 9))
    for u, v in graph.edges:
        shared = set(graph.nodes[u]["lines"]) & set(graph.nodes[v]["lines"])
        color = LINE_COLORS[sorted(shared)[0]] if shared else "#999999"
        ax.plot(
            [graph.nodes[u]["lon"], graph.nodes[v]["lon"]],
            [graph.nodes[u]["lat"], graph.nodes[v]["lat"]],
            color=color, lw=1.6, alpha=0.75, zorder=1,
        )
    sizes = [35 + 1100 * between[n] for n in graph.nodes]
    ax.scatter(
        [graph.nodes[n]["lon"] for n in graph.nodes],
        [graph.nodes[n]["lat"] for n in graph.nodes],
        s=sizes, c=[between[n] for n in graph.nodes], cmap="YlOrRd",
        edgecolors="k", linewidths=0.4, zorder=2,
    )
    # station names are in the ranking figure; labels overlap here
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Tehran metro network — node size/colour = betweenness centrality")
    ax.set_aspect(1.25)
    fig.tight_layout()
    fig.savefig(FIG / "network_bottlenecks.png", dpi=200)
    plt.close(fig)


def fig_ranking(table):
    top = table.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top.station, top.betweenness, color="#c0392b")
    ax.set_xlabel("Betweenness centrality")
    ax.set_title("Top 15 bottleneck stations")
    fig.tight_layout()
    fig.savefig(FIG / "bottleneck_ranking.png", dpi=200)
    plt.close(fig)


def fig_removal(impact, cumulative):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].barh(impact.removed.iloc[::-1], impact.stations_cut_off.iloc[::-1],
                 color="#2471a3")
    axes[0].set_xlabel("Stations cut off from the largest component")
    axes[0].set_title("Closing one station")
    axes[1].plot(cumulative.k, cumulative.reachable_share_of_remaining,
                 marker="o", color="#c0392b")
    axes[1].set_xlabel("Top bottleneck stations closed together (k)")
    axes[1].set_ylabel("Share of remaining stations still connected")
    axes[1].set_title("Cumulative closure")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "removal_impact.png", dpi=200)
    plt.close(fig)


def fig_clusters(emb, roles, clusters, names):
    coords = PCA(n_components=2, random_state=0).fit_transform(emb)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharex=True, sharey=True)
    for role, color in ROLE_COLORS.items():
        mask = np.array([r == role for r in roles])
        axes[0].scatter(coords[mask, 0], coords[mask, 1], s=42, label=role,
                        color=color, alpha=0.85, edgecolors="k", linewidths=0.3)
    axes[0].set_title("GCN embeddings (PCA), coloured by real role")
    axes[0].legend()
    axes[1].scatter(coords[:, 0], coords[:, 1], s=42, c=clusters,
                    cmap="tab10", alpha=0.85, edgecolors="k", linewidths=0.3)
    axes[1].set_title("KMeans clusters of the embeddings")
    for ax in axes:
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
    fig.tight_layout()
    fig.savefig(FIG / "embedding_clusters.png", dpi=200)
    plt.close(fig)
    return coords


def main():
    stations = load_stations()
    graph = build_graph(stations)
    names = list(graph.nodes)
    base = network_stats(graph)
    print("base:", base)

    table = centrality_table(graph)
    table.to_csv(RES / "centrality.csv", index=False)
    print(table.head(15).to_string(index=False))

    top10 = list(table.head(10).station)
    impact = removal_impact(graph, top10)
    impact.to_csv(RES / "removal_impact.csv", index=False)
    print(impact.to_string(index=False))

    cumulative = cumulative_removal(graph, top10)
    cumulative.to_csv(RES / "cumulative_removal.csv", index=False)
    print(cumulative.to_string(index=False))

    roles = [station_role(graph, n) for n in names]
    role_counts = {r: roles.count(r) for r in set(roles)}
    print("roles:", role_counts)

    emb, gnn_metrics = train_embeddings(graph, names)
    print("gnn:", gnn_metrics)
    clusters = KMeans(n_clusters=7, n_init=20, random_state=0).fit_predict(emb)
    role_ids = np.array([{"transfer": 0, "terminus": 1, "regular": 2}[r]
                         for r in roles])
    cluster_metrics = {
        "silhouette": float(silhouette_score(emb, clusters)),
        "ari_vs_role": float(adjusted_rand_score(role_ids, clusters)),
    }
    # how pure is each cluster w.r.t. the majority role?
    purity = []
    for c in range(7):
        members = [roles[i] for i in range(len(names)) if clusters[i] == c]
        majority = max(set(members), key=members.count)
        purity.append({
            "cluster": c, "size": len(members),
            "majority_role": majority,
            "majority_share": members.count(majority) / len(members),
            "transfer_stations": members.count("transfer"),
            "termini": members.count("terminus"),
            "dominant_lines": sorted(
                {l for i in range(len(names)) if clusters[i] == c
                 for l in graph.nodes[names[i]]["lines"]}),
            "centre_lat": float(np.mean([graph.nodes[names[i]]["lat"]
                                         for i in range(len(names))
                                         if clusters[i] == c])),
            "centre_lon": float(np.mean([graph.nodes[names[i]]["lon"]
                                         for i in range(len(names))
                                         if clusters[i] == c])),
        })
    print("clusters:", cluster_metrics, purity)

    fig_network(graph, table)
    fig_ranking(table)
    fig_removal(impact, cumulative)
    fig_clusters(emb, roles, clusters, names)

    results = {
        "base_network": base,
        "lines": {str(l): sum(1 for n in names if l in graph.nodes[n]["lines"])
                  for l in range(1, 8)},
        "role_counts": role_counts,
        "top_bottlenecks": table.head(15)[
            ["station", "station_fa", "lines", "degree", "betweenness", "closeness"]
        ].to_dict("records"),
        "removal_impact": impact.to_dict("records"),
        "cumulative_removal": cumulative.to_dict("records"),
        "gnn": gnn_metrics,
        "clusters": cluster_metrics,
        "cluster_purity": purity,
    }
    with open(ROOT / "results.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print("wrote figures/, results/, results.json")


if __name__ == "__main__":
    main()
