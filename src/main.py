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
    1: "#E0001F", 2: "#2F4389", 3: "#67C5F5", 4: "#F8E100",
    5: "#007E46", 6: "#EF639F", 7: "#7F0B74",
}
ROLE_COLORS = {"transfer": "#d62728", "terminus": "#2ca02c", "regular": "#7f7f7f"}
ROLE_FA = {"transfer": "تقاطعی", "terminus": "پایانه", "regular": "معمولی"}
FA_DIGITS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")

def fa(text):
    """Persian label; matplotlib shapes RTL text itself (raqm)."""
    return str(text)


def fa_num(value, digits=2):
    return f"{value:.{digits}f}".translate(FA_DIGITS).replace(".", "٫")


plt.rcParams["font.family"] = ["Noto Sans Arabic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _draw_lines(ax, graph, lw=3.2):
    for u, v in graph.edges:
        shared = set(graph.nodes[u]["lines"]) & set(graph.nodes[v]["lines"])
        color = LINE_COLORS[sorted(shared)[0]] if shared else LINE_COLORS[4]
        xs = [graph.nodes[u]["lon"], graph.nodes[v]["lon"]]
        ys = [graph.nodes[u]["lat"], graph.nodes[v]["lat"]]
        ax.plot(xs, ys, color="white", lw=lw + 2.2, solid_capstyle="round", zorder=1)
        ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="round", zorder=2)


def _draw_stations(ax, graph, between, top, label_top=False, label_transfer=False):
    _draw_lines(ax, graph, lw=3.2)
    regular = [n for n in graph.nodes if len(graph.nodes[n]["lines"]) == 1]
    transfer = [n for n in graph.nodes if len(graph.nodes[n]["lines"]) > 1]
    ax.scatter([graph.nodes[n]["lon"] for n in regular],
               [graph.nodes[n]["lat"] for n in regular],
               s=30, c="white", edgecolors="#333333", linewidths=0.7, zorder=4)
    ax.scatter([graph.nodes[n]["lon"] for n in transfer],
               [graph.nodes[n]["lat"] for n in transfer],
               s=120, c="white", edgecolors="black", linewidths=1.8, zorder=5)
    ax.scatter([graph.nodes[n]["lon"] for n in top],
               [graph.nodes[n]["lat"] for n in top],
               s=[300 + 2600 * between[n] for n in top],
               facecolors="none", edgecolors="#c0392b", linewidths=2.1, zorder=6)
    if label_transfer:
        for n in transfer:
            if n in top:
                continue
            ax.annotate(fa(graph.nodes[n]["name_fa"]),
                        (graph.nodes[n]["lon"], graph.nodes[n]["lat"]),
                        xytext=(7, 7), textcoords="offset points", fontsize=9,
                        color="#333333", zorder=7,
                        bbox=dict(boxstyle="round,pad=0.18", fc="white",
                                  ec="none", alpha=0.78))
    if label_top:
        offsets = {
            "Teatr-e Shahr": (-58, 22), "Towhid": (-58, 14),
            "Meydan-e Enghelab-e Eslami": (-150, -52), "Shademan": (-84, -18),
            "Mahdiyeh": (14, -24), "Meydan-e Mohammadiyeh": (16, 4),
            "Meydan-e Hazrat Vali Asr": (16, 14), "Shahid Beheshti": (16, 10),
        }
        for n in top:
            ax.annotate(
                fa(graph.nodes[n]["name_fa"]),
                (graph.nodes[n]["lon"], graph.nodes[n]["lat"]),
                xytext=offsets.get(n, (10, 10)), textcoords="offset points",
                fontsize=11, fontweight="bold", zorder=8,
                bbox=dict(boxstyle="round,pad=0.28", fc="white",
                          ec="#c0392b", alpha=0.95),
                arrowprops=dict(arrowstyle="-", color="#c0392b", lw=1.0),
            )


def fig_network(graph, table):
    between = dict(zip(table.station, table.betweenness))
    top = list(table.head(8).station)
    fig, (ax, zoom) = plt.subplots(
        1, 2, figsize=(17, 9.5), gridspec_kw={"width_ratios": [1.12, 1]})
    fig.patch.set_facecolor("#f7f5ef")
    for axis in (ax, zoom):
        axis.set_facecolor("#f7f5ef")
        axis.set_aspect(1.23)
        axis.grid(alpha=0.18)

    _draw_stations(ax, graph, between, top)
    for n in graph.nodes:
        if graph.degree(n) == 1:
            ax.annotate(fa(graph.nodes[n]["name_fa"]),
                        (graph.nodes[n]["lon"], graph.nodes[n]["lat"]),
                        xytext=(6, 6), textcoords="offset points", fontsize=9,
                        color="#444444", zorder=7)
    handles = [plt.Line2D([0], [0], color=LINE_COLORS[l], lw=4,
                          label=fa(f"خط {l}".translate(FA_DIGITS)))
               for l in range(1, 8)]
    handles += [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="white",
                   markeredgecolor="black", markersize=9, label=fa("ایستگاه تقاطعی")),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="none",
                   markeredgecolor="#c0392b", markersize=13, markeredgewidth=2,
                   label=fa("گلوگاه اصلی (اندازهٔ حلقه = مرکزیت بینابینی)")),
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.72), fontsize=9.5, framealpha=0.95)
    ax.set_xlabel(fa("طول جغرافیایی"))
    ax.set_ylabel(fa("عرض جغرافیایی"))
    ax.set_title(fa("کل شبکه؛ هر خط با رنگ خودش"), fontsize=15, fontweight="bold")

    _draw_stations(zoom, graph, between, top, label_top=True, label_transfer=True)
    zoom.set_xlim(51.30, 51.515)
    zoom.set_ylim(35.635, 35.765)
    zoom.set_xlabel(fa("طول جغرافیایی"))
    zoom.set_ylabel(fa("عرض جغرافیایی"))
    zoom.set_title(fa("بزرگ‌نمایی مرکز شهر و گلوگاه‌های اصلی"),
                   fontsize=15, fontweight="bold")
    # show the zoomed region on the full map
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((51.30, 35.635), 0.215, 0.13, fill=False,
                           edgecolor="#c0392b", lw=1.8, linestyle="--", zorder=9))

    fig.suptitle(fa("نقشهٔ شبکهٔ متروی تهران و گلوگاه‌های اصلی"),
                 fontsize=19, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIG / "network_bottlenecks.png", dpi=200,
                facecolor=fig.get_facecolor())
    plt.close(fig)


def fig_ranking(table):
    top = table.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 6.5))
    bars = ax.barh([fa(x) for x in top.station_fa], top.betweenness, color="#c0392b")
    for bar, value in zip(bars, top.betweenness):
        ax.text(value + 0.008, bar.get_y() + bar.get_height() / 2,
                fa_num(value, 3), va="center", fontsize=10)
    ax.set_xlim(0, max(top.betweenness) * 1.16)
    ax.set_xlabel(fa("مرکزیت بینابینی (betweenness centrality)"))
    ax.set_title(fa("پانزده ایستگاه گلوگاهی اصلی"), fontsize=15, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "bottleneck_ranking.png", dpi=200)
    plt.close(fig)


def fig_removal(impact, cumulative):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    fa_names = impact.removed_fa if "removed_fa" in impact else impact.removed
    bars = axes[0].barh([fa(x) for x in fa_names.iloc[::-1]],
                        impact.stations_cut_off.iloc[::-1], color="#2471a3")
    for bar, value in zip(bars, impact.stations_cut_off.iloc[::-1]):
        axes[0].text(value + 0.4, bar.get_y() + bar.get_height() / 2,
                     str(int(value)).translate(FA_DIGITS), va="center", fontsize=10)
    axes[0].set_xlim(0, max(impact.stations_cut_off.max(), 1) * 1.18)
    axes[0].set_xlabel(fa("ایستگاه‌های جداشده از مؤلفهٔ اصلی"))
    axes[0].set_title(fa("بستن یک ایستگاه"), fontweight="bold")
    axes[0].grid(axis="x", alpha=0.25)
    axes[1].plot(cumulative.k, cumulative.reachable_share_of_remaining * 100,
                 marker="o", color="#c0392b", lw=2.4)
    for x, y in zip(cumulative.k, cumulative.reachable_share_of_remaining * 100):
        axes[1].annotate(fa_num(y, 1) + "٪", (x, y), xytext=(0, 8),
                         textcoords="offset points", ha="center", fontsize=9)
    axes[1].set_xlabel(fa("تعداد گلوگاه‌های اصلیِ هم‌زمان بسته (k)"))
    axes[1].set_ylabel(fa("سهم ایستگاه‌های باقی‌ماندهٔ هنوز متصل (درصد)"))
    axes[1].set_title(fa("بسته‌شدن هم‌زمان گلوگاه‌ها"), fontweight="bold")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "removal_impact.png", dpi=200)
    plt.close(fig)


def fig_clusters(emb, roles, clusters, names):
    coords = PCA(n_components=2, random_state=0).fit_transform(emb)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharex=True, sharey=True)
    for role, color in ROLE_COLORS.items():
        mask = np.array([r == role for r in roles])
        axes[0].scatter(coords[mask, 0], coords[mask, 1], s=48,
                        label=fa(ROLE_FA[role]), color=color, alpha=0.88,
                        edgecolors="k", linewidths=0.3)
    axes[0].set_title(fa("تعبیه‌های GCN با PCA، رنگ بر اساس نقش واقعی"),
                      fontweight="bold")
    axes[0].legend()
    axes[1].scatter(coords[:, 0], coords[:, 1], s=48, c=clusters,
                    cmap="tab10", alpha=0.88, edgecolors="k", linewidths=0.3)
    axes[1].set_title(fa("خوشه‌های KMeans روی تعبیه‌ها"), fontweight="bold")
    for ax in axes:
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.grid(alpha=0.2)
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
