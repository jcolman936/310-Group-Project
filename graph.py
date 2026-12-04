"""
graph.py
Weighted undirected graph stored as an adjacency list, plus a loader for
data/campus_graph.json (produced by build_graph.py).

Representation:
    adj[u] = [(v, weight), ...]     weight = walking distance in meters
Space is O(V + E), and iterating the neighbors of a node is O(deg(u)),
which is what Dijkstra needs.
"""

import json
from pathlib import Path

DEFAULT_PATH = Path(__file__).parent / "data" / "campus_graph.json"


class Graph:
    def __init__(self):
        self.adj = {}        # node id (int) -> list of (neighbor id, weight)
        self.coords = {}     # node id (int) -> (lat, lon), used for maps/A*
        self.buildings = {}  # building name -> node id (int)

    # ----- building the graph -------------------------------------------
    def add_node(self, u):
        if u not in self.adj:
            self.adj[u] = []

    def add_edge(self, u, v, weight):
        """Add an undirected edge u -- v with the given weight."""
        if weight < 0:
            raise ValueError("Dijkstra requires non-negative weights")
        self.add_node(u)
        self.add_node(v)
        self.adj[u].append((v, weight))
        self.adj[v].append((u, weight))

    # ----- queries -------------------------------------------------------
    def neighbors(self, u):
        return self.adj[u]

    def num_nodes(self):
        return len(self.adj)

    def num_edges(self):
        # every undirected edge is stored twice (once per endpoint)
        return sum(len(nbrs) for nbrs in self.adj.values()) // 2

    def building_node(self, name):
        """Return the node id for a building name (case-insensitive)."""
        for b, node in self.buildings.items():
            if b.lower() == name.lower():
                return node
        raise KeyError(f"Unknown building: {name!r}. Options: {sorted(self.buildings)}")

    # ----- loading -------------------------------------------------------
    @classmethod
    def from_json(cls, path=DEFAULT_PATH):
        with open(path) as f:
            data = json.load(f)

        g = cls()
        for u, v, w in data["edges"]:
            g.add_edge(int(u), int(v), float(w))

        # JSON object keys are always strings, so convert node ids back to int.
        for node_id, (lat, lon) in data.get("nodes", {}).items():
            g.coords[int(node_id)] = (lat, lon)

        for name, node_id in data.get("buildings", {}).items():
            node_id = int(node_id)
            if node_id not in g.adj:
                raise ValueError(f"Building {name!r} points to node {node_id}, which is not in the graph")
            g.buildings[name] = node_id

        return g


if __name__ == "__main__":
    # Quick check: python graph.py
    g = Graph.from_json()
    print(f"Nodes: {g.num_nodes()}")
    print(f"Edges: {g.num_edges()}")
    print(f"Buildings loaded: {len(g.buildings)}")
    for name, node in g.buildings.items():
        print(f"  {name}: node {node}, {len(g.neighbors(node))} neighbor(s)")
