"""Centrality analysis and station-removal simulation."""
from __future__ import annotations

import networkx as nx
import pandas as pd


def centrality_table(graph: nx.Graph) -> pd.DataFrame:
    between = nx.betweenness_centrality(graph)
    close = nx.closeness_centrality(graph)
    rows = [
        {
            "station": name,
            "station_fa": graph.nodes[name]["name_fa"],
            "lines": "-".join(map(str, graph.nodes[name]["lines"])),
            "degree": graph.degree(name),
            "betweenness": between[name],
            "closeness": close[name],
        }
        for name in graph.nodes
    ]
    return pd.DataFrame(rows).sort_values("betweenness", ascending=False)


def network_stats(graph: nx.Graph) -> dict:
    """Connectivity summary; path lengths on the largest component."""
    components = sorted(nx.connected_components(graph), key=len, reverse=True)
    largest = graph.subgraph(components[0])
    return {
        "stations": graph.number_of_nodes(),
        "links": graph.number_of_edges(),
        "components": len(components),
        "largest_component": len(components[0]),
        "reachable_share": len(components[0]) / graph.number_of_nodes(),
        "avg_path_largest": nx.average_shortest_path_length(largest),
        "diameter_largest": nx.diameter(largest),
    }


def removal_impact(graph: nx.Graph, stations: list[str]) -> pd.DataFrame:
    """Remove stations one at a time and measure the damage."""
    base = network_stats(graph)
    rows = []
    for name in stations:
        reduced = graph.copy()
        reduced.remove_node(name)
        stats = network_stats(reduced)
        rows.append(
            {
                "removed": name,
                "removed_fa": graph.nodes[name]["name_fa"],
                "components": stats["components"],
                "largest_component": stats["largest_component"],
                "stations_cut_off": (graph.number_of_nodes() - 1)
                - stats["largest_component"],
                "avg_path_largest": stats["avg_path_largest"],
                "avg_path_change_pct": 100
                * (stats["avg_path_largest"] - base["avg_path_largest"])
                / base["avg_path_largest"],
            }
        )
    return pd.DataFrame(rows)


def cumulative_removal(graph: nx.Graph, ranked: list[str]) -> pd.DataFrame:
    """Remove the top-k bottleneck stations together, for k = 1..len."""
    rows = []
    for k in range(1, len(ranked) + 1):
        reduced = graph.copy()
        reduced.remove_nodes_from(ranked[:k])
        stats = network_stats(reduced)
        rows.append(
            {
                "k": k,
                "removed": ", ".join(ranked[:k]),
                "components": stats["components"],
                "largest_component": stats["largest_component"],
                "reachable_share_of_remaining": stats["reachable_share"],
            }
        )
    return pd.DataFrame(rows)
