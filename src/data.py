"""Load the Tehran metro station graph.

Data source: https://github.com/mostafa-kheibary/tehran-metro-data
(stations.json). Each station entry carries English/Persian names, the
lines it belongs to, geographic coordinates, amenity flags and a
``relations`` list naming its directly connected neighbours.
"""
from __future__ import annotations

import json
from pathlib import Path

import networkx as nx

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "stations.json"

AMENITIES = [
    "wc", "coffeeShop", "groceryStore", "fastFood", "atm", "elevator",
    "bicycleParking", "cleanFood", "blindPath", "fireSuppressionSystem",
    "fireExtinguisher", "metroPolice", "creditTicketSales",
    "waitingChair", "camera", "trashCan", "freeWifi", "prayerRoom",
]


def load_stations(path: Path = DATA_PATH) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def build_graph(stations: dict) -> nx.Graph:
    """Undirected station graph; an edge means a direct metro link."""
    graph = nx.Graph()
    for name, info in stations.items():
        graph.add_node(
            name,
            name_fa=info.get("translations", {}).get("fa", ""),
            lines=tuple(info.get("lines", [])),
            lon=info["longitude"],
            lat=info["latitude"],
            disabled=bool(info.get("disabled")),
            amenities={a: bool(info.get(a)) for a in AMENITIES},
        )
    for name, info in stations.items():
        for neighbour in info.get("relations", []):
            if neighbour in stations:
                graph.add_edge(name, neighbour)
    return graph


def station_role(graph: nx.Graph, name: str) -> str:
    """transfer / terminus / regular, from lines and degree."""
    if len(graph.nodes[name]["lines"]) > 1:
        return "transfer"
    if graph.degree(name) == 1:
        return "terminus"
    return "regular"
