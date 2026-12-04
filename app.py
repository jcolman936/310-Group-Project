"""
app.py
Command-line app: pick two CS buildings on UNL City Campus and get the
shortest walking route between them (Dijkstra with a binary heap).

    python app.py

Needs data/campus_graph.json (created by build_graph.py).
Optional: matplotlib (pip install matplotlib) to draw the route on a map.
"""

import math
import time
from pathlib import Path

from dijkstra import shortest_path
from graph import Graph

WALK_SPEED = 1.4  # meters per second, a typical average walking speed
METERS_TO_FEET = 3.28084
MAPS_DIR = Path(__file__).parent / "Maps"

def format_duration(seconds):
    minutes, secs = divmod(int(round(seconds)), 60)
    return f"{minutes} min {secs:02d} s" if minutes else f"{secs} s"


def pick_building(prompt, names):
    """Ask for a building by number or (partial) name. Returns None to quit."""
    while True:
        raw = input(prompt).strip()
        if raw.lower() in ("q", "quit", "exit"):
            return None
        if raw.isdigit() and 1 <= int(raw) <= len(names):
            return names[int(raw) - 1]
        matches = [n for n in names if raw and raw.lower() in n.lower()]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            print(f"  '{raw}' matches more than one building, please be more specific.")
        else:
            print(f"  Please enter a number from 1 to {len(names)}, a building name, or q to quit.")


def draw_map(g, path, start_name, end_name):
    """Draw the campus walking network with the route highlighted."""
    try:
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection
    except ImportError:
        print("  matplotlib is not installed (pip install matplotlib), so no map was drawn.")
        return
    if not g.coords:
        print("  No node coordinates in the data file, so no map was drawn.")
        return

    def xy(node):
        lat, lon = g.coords[node]
        return lon, lat

    segments = [[xy(u), xy(v)] for u, nbrs in g.adj.items() for v, _ in nbrs
                if u < v and u in g.coords and v in g.coords]

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.add_collection(LineCollection(segments, colors="#cccccc", linewidths=0.6))

    route_x, route_y = zip(*(xy(n) for n in path))
    ax.plot(route_x, route_y, color="#d62728", linewidth=3, label="Shortest route", zorder=3)

    for name, node in g.buildings.items():
        x, y = xy(node)
        ax.plot(x, y, "o", color="#444444", markersize=5, zorder=4)
        ax.annotate(name, (x, y), textcoords="offset points", xytext=(6, 5), fontsize=8, zorder=5)
    ax.plot(*xy(g.buildings[start_name]), "o", color="#2ca02c", markersize=11, label="Start", zorder=6)
    ax.plot(*xy(g.buildings[end_name]), "*", color="#d62728", markersize=16, label="Destination", zorder=6)

    # Zoom to the buildings and the route, with some padding.
    pts = [xy(node) for node in g.buildings.values()] + list(zip(route_x, route_y))
    xs, ys = zip(*pts)
    pad_x, pad_y = 0.0012, 0.0008
    ax.set_xlim(min(xs) - pad_x, max(xs) + pad_x)
    ax.set_ylim(min(ys) - pad_y, max(ys) + pad_y)
    ax.set_aspect(1 / math.cos(math.radians(sum(ys) / len(ys))))  # keep shapes undistorted
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(f"{start_name} to {end_name}")
    ax.ticklabel_format(useOffset=False, style="plain")  # avoid the "-9.67e1" axis offset
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False)
    fig.tight_layout()

    MAPS_DIR.mkdir(exist_ok=True)
    safe = lambda s: s.replace(" ", "_")
    out = MAPS_DIR / f"route_{safe(start_name)}_to_{safe(end_name)}.png"
    fig.savefig(out, dpi=150)
    print(f"  Map saved to {out.relative_to(Path(__file__).parent)}")
    if "agg" not in plt.get_backend().lower():
        plt.show()  # opens a window; close it to continue
    plt.close(fig)


def main():
    try:
        g = Graph.from_json()
    except FileNotFoundError:
        print("Could not find data/campus_graph.json. Run build_graph.py first.")
        return

    names = sorted(g.buildings)
    print("=" * 56)
    print(" UNL City Campus walking route finder (Dijkstra)")
    print("=" * 56)

    try:
        while True:
            print("\nBuildings:")
            for i, name in enumerate(names, 1):
                print(f"  {i}. {name}")

            start = pick_building("\nStart (number or name, q to quit): ", names)
            if start is None:
                break
            end = pick_building("Destination (number or name, q to quit): ", names)
            if end is None:
                break
            if start == end:
                print("\nYou're already there! Pick two different buildings.")
                continue

            t0 = time.perf_counter()
            dist, path = shortest_path(g, g.buildings[start], g.buildings[end])
            elapsed_ms = (time.perf_counter() - t0) * 1000

            print(f"\n{start}  ->  {end}")
            if path is None:
                print("  No walking route found between these buildings.")
                continue
            print(f"  Distance:     {dist:,.0f} m  ({dist * METERS_TO_FEET:,.0f} ft)")
            print(f"  Walking time: about {format_duration(dist / WALK_SPEED)} at {WALK_SPEED} m/s")
            print(f"  Route:        {len(path)} path points (computed in {elapsed_ms:.1f} ms)")

            if input("\nDraw this route on a map? [y/N]: ").strip().lower() in ("y", "yes"):
                draw_map(g, path, start, end)
    except (KeyboardInterrupt, EOFError):
        print()

    print("Goodbye!")


if __name__ == "__main__":
    main()
