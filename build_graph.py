"""
build_graph.py
Downloads the walking network around UNL City Campus from OpenStreetMap,
snaps each CS building to its nearest graph node, and writes everything to
data/campus_graph.json so our own Dijkstra code can load it.

Run once (needs internet), then commit data/campus_graph.json to GitHub so
teammates do not need to re-run it:
    python build_graph.py

Install first:  pip install osmnx networkx
"""

import json
import math
from pathlib import Path

import networkx as nx
import osmnx as ox


BUILDINGS = {
    "Avery Hall": (40.81959967982537, -96.70454796382198),
    "Carol Pope Edwards Hall": (40.82209953370935, -96.70072871233292),
    "Kiewit Hall": (40.82134797192892, -96.69640540491781),
    "Louise Pound Hall": (40.817851229863194, -96.70349225888728),
    "Nebraska Hall": (40.82329541950278, -96.69743389327677),
    "Scott Engineering Center": (40.82197449455613, -96.6976111786075),
    "Burnett Hall": (40.819361, -96.703333),
}

# How far (meters) to download around the center of the buildings.
# Increase if a building ends up far from its snapped node.
RADIUS_M = 1000

OUTPUT_PATH = Path(__file__).parent / "data" / "campus_graph.json"


def haversine_m(lat1, lon1, lat2, lon2):
    """Distance in meters between two lat/lon points."""
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def nearest_node(G, lat, lon):
    """Find the graph node closest to (lat, lon). Simple linear scan."""
    best_id, best_d = None, float("inf")
    for node_id, data in G.nodes(data=True):
        d = haversine_m(lat, lon, data["y"], data["x"])
        if d < best_d:
            best_id, best_d = node_id, d
    return best_id, best_d


def main():
    missing = [name for name, coord in BUILDINGS.items() if coord is None]
    if missing:
        raise SystemExit(f"Fill in coordinates for: {', '.join(missing)}")

    # Center the download on the average of the building coordinates.
    center_lat = sum(c[0] for c in BUILDINGS.values()) / len(BUILDINGS)
    center_lon = sum(c[1] for c in BUILDINGS.values()) / len(BUILDINGS)
    print(f"Downloading walking network around ({center_lat:.5f}, {center_lon:.5f}) ...")

    G = ox.graph_from_point((center_lat, center_lon), dist=RADIUS_M, network_type="walk")
    print(f"Downloaded {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    # Collapse to an undirected graph, keeping the shortest edge when there
    # are parallel edges between the same two nodes. Lengths are in meters.
    edge_weights = {}
    for u, v, data in G.edges(data=True):
        if u == v:
            continue 
        key = (min(u, v), max(u, v))
        length = data["length"]
        if key not in edge_weights or length < edge_weights[key]:
            edge_weights[key] = length

    # Keep only the largest connected piece so every node can reach every other.
    U = nx.Graph()
    for (u, v), w in edge_weights.items():
        U.add_edge(u, v, weight=w)
    largest = max(nx.connected_components(U), key=len)
    edge_weights = {k: w for k, w in edge_weights.items() if k[0] in largest and k[1] in largest}
    print(f"Largest connected component: {len(largest)} nodes, {len(edge_weights)} edges")

    # Snap each building to its nearest node (only among nodes we kept).
    kept = G.subgraph(largest)
    building_nodes = {}
    for name, (lat, lon) in BUILDINGS.items():
        node_id, dist = nearest_node(kept, lat, lon)
        building_nodes[name] = node_id
        warn = "  <-- far! check coordinates or raise RADIUS_M" if dist > 75 else ""
        print(f"  {name}: node {node_id} ({dist:.0f} m away){warn}")

    # Node coordinates are saved so we can draw maps later.
    nodes = {str(n): [G.nodes[n]["y"], G.nodes[n]["x"]] for n in largest}

    output = {
        "edges": [[u, v, round(w, 2)] for (u, v), w in edge_weights.items()],
        "nodes": nodes,                
        "buildings": building_nodes,   
    }

    OUTPUT_PATH.parent.mkdir(exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(output, f)
    print(f"Wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
