"""
dijkstra.py
Two implementations of Dijkstra's single-source shortest path algorithm,
so we can compare their running times in benchmark.py.

    dijkstra_heap   binary min-heap (heapq), O((V + E) log V)
    dijkstra_array  linear scan for the next node, O(V^2)

Both return (dist, prev):
    dist[v] = length of the shortest path from source to v (inf if unreachable)
    prev[v] = node before v on that shortest path (None for source/unreachable)
Pass a target to stop early once the target's distance is final.
"""

import heapq
import math


def dijkstra_heap(graph, source, target=None):
    dist = {u: math.inf for u in graph.adj}
    prev = {u: None for u in graph.adj}
    dist[source] = 0.0

    heap = [(0.0, source)]  # (distance, node)
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue  # stale entry: u was already reached by a shorter path
        if u == target:
            break  # target's distance is final
        for v, w in graph.neighbors(u):
            new_d = d + w
            if new_d < dist[v]:
                dist[v] = new_d
                prev[v] = u
                heapq.heappush(heap, (new_d, v))  # lazy insert instead of decrease-key
    return dist, prev


def dijkstra_array(graph, source, target=None):
    dist = {u: math.inf for u in graph.adj}
    prev = {u: None for u in graph.adj}
    dist[source] = 0.0

    unvisited = set(graph.adj)
    while unvisited:
        # O(V) scan for the closest unvisited node
        u = min(unvisited, key=dist.__getitem__)
        if dist[u] == math.inf:
            break  # everything left is unreachable
        unvisited.remove(u)
        if u == target:
            break
        for v, w in graph.neighbors(u):
            new_d = dist[u] + w
            if new_d < dist[v]:
                dist[v] = new_d
                prev[v] = u
    return dist, prev


def reconstruct_path(prev, source, target):
    """Walk the prev pointers back from target. Returns None if unreachable."""
    path = []
    node = target
    while node is not None:
        path.append(node)
        node = prev[node]
    path.reverse()
    if path[0] != source:
        return None
    return path


def shortest_path(graph, source, target, method="heap"):
    """Return (distance, path) between two node ids; (inf, None) if unreachable."""
    algo = dijkstra_heap if method == "heap" else dijkstra_array
    dist, prev = algo(graph, source, target)
    if dist[target] == math.inf:
        return math.inf, None
    return dist[target], reconstruct_path(prev, source, target)


if __name__ == "__main__":
    # Demo on the real campus graph: python dijkstra.py
    from graph import Graph

    g = Graph.from_json()
    names = sorted(g.buildings)
    src, dst = g.building_node(names[0]), g.building_node(names[-1])
    for method in ("heap", "array"):
        d, path = shortest_path(g, src, dst, method)
        print(f"{method:>5}: {names[0]} -> {names[-1]} = {d:.1f} m over {len(path)} nodes")
