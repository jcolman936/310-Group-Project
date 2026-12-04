"""
benchmark.py
Simulations for the report: compares the running time of the two Dijkstra
implementations (binary heap vs simple array).

Experiments
  1. Scaling:  random sparse graphs, n = 100 ... 10,000 nodes
  2. Density:  fixed n, increasing number of edges (where does the array win?)
  3. Campus:   every pair of CS buildings on the real UNL walking graph

Usage
    python benchmark.py            full run (a few minutes)
    python benchmark.py --quick    small run to test that everything works
    python benchmark.py --show     also open the plot windows

Output goes to the results/ folder (CSV tables + PNG plots).
"""

import argparse
import csv
import itertools
import math
import random
import time
from pathlib import Path

from dijkstra import dijkstra_array, dijkstra_heap, shortest_path
from graph import Graph

MAPS_DIR = Path(__file__).parent / "Maps"
SEED = 310 


# ---------------------------------------------------------------------------
# Synthetic graph generator
# ---------------------------------------------------------------------------
def random_graph(n, avg_degree=4, seed=SEED, max_weight=100.0):
    """Connected random graph with n nodes and about n * avg_degree / 2 edges.

    A random spanning tree guarantees connectivity; extra random edges are
    then added until the target edge count is reached. Weights are uniform in
    [1, max_weight]. avg_degree = 4 is similar to a sidewalk/road network.
    """
    rng = random.Random(seed)
    g = Graph()
    for u in range(n):
        g.add_node(u)

    edges = set()

    def add(u, v):
        key = (min(u, v), max(u, v))
        if u == v or key in edges:
            return
        edges.add(key)
        g.add_edge(u, v, rng.uniform(1.0, max_weight))

    for v in range(1, n):
        add(v, rng.randrange(v))

    target = min(int(n * avg_degree / 2), n * (n - 1) // 2)
    while len(edges) < target:
        add(rng.randrange(n), rng.randrange(n))
    return g


# ---------------------------------------------------------------------------
# Timing helpers
# ---------------------------------------------------------------------------
def timed(fn, *args):
    start = time.perf_counter()
    result = fn(*args)
    return time.perf_counter() - start, result


def same_distances(d1, d2):
    return all(math.isclose(d1[u], d2[u], rel_tol=1e-9, abs_tol=1e-9) for u in d1)


def time_both(g, sources, skip_array=False):
    """Run full single-source Dijkstra from each source.

    Returns (mean heap seconds, mean array seconds or None). Also checks that
    both algorithms give identical distances (correctness check).
    """
    heap_times, array_times = [], []
    for s in sources:
        t_heap, (d_heap, _) = timed(dijkstra_heap, g, s)
        heap_times.append(t_heap)
        if not skip_array:
            t_arr, (d_arr, _) = timed(dijkstra_array, g, s)
            array_times.append(t_arr)
            if not same_distances(d_heap, d_arr):
                raise AssertionError("Heap and array versions disagree!")
    mean = lambda xs: sum(xs) / len(xs)
    return mean(heap_times), (mean(array_times) if array_times else None)


def fit_exponent(xs, ys):
    """Least-squares slope of log(y) vs log(x): y ~ x^slope."""
    pts = [(math.log(x), math.log(y)) for x, y in zip(xs, ys) if y is not None and y > 0]
    if len(pts) < 2:
        return None
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    num = sum((px - mx) * (py - my) for px, py in pts)
    den = sum((px - mx) ** 2 for px, _ in pts)
    return num / den


def fmt_ms(seconds):
    return "      -" if seconds is None else f"{seconds * 1000:9.2f}"


def write_csv(path, header, rows):
    MAPS_DIR.mkdir(exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"  saved {path.relative_to(Path(__file__).parent)}")


# ---------------------------------------------------------------------------
# Experiment 1: scaling with graph size
# ---------------------------------------------------------------------------
def scaling_experiment(sizes, trials, avg_degree=4, array_max_n=10_000):
    print(f"\n=== Experiment 1: scaling (avg degree {avg_degree}, {trials} random sources per size) ===")
    print(f"{'nodes':>8} {'edges':>8} {'heap (ms)':>10} {'array (ms)':>11} {'array/heap':>11}")
    rng = random.Random(SEED)
    rows = []
    for n in sizes:
        g = random_graph(n, avg_degree)
        sources = rng.sample(range(n), min(trials, n))
        heap_s, array_s = time_both(g, sources, skip_array=n > array_max_n)
        ratio = (array_s / heap_s) if array_s else None
        rows.append((n, g.num_edges(), heap_s, array_s))
        print(f"{n:>8} {g.num_edges():>8} {fmt_ms(heap_s)} {fmt_ms(array_s)} "
              f"{'' if ratio is None else f'{ratio:10.1f}x'}", flush=True)

    ns = [r[0] for r in rows]
    print(f"  empirical growth: heap ~ n^{fit_exponent(ns, [r[2] for r in rows]):.2f}", end="")
    arr = fit_exponent(ns, [r[3] for r in rows])
    print(f", array ~ n^{arr:.2f}" if arr is not None else "")
    write_csv(MAPS_DIR / "scaling.csv", ["nodes", "edges", "heap_seconds", "array_seconds"], rows)
    return rows


# ---------------------------------------------------------------------------
# Experiment 2: scaling with graph density
# ---------------------------------------------------------------------------
def density_experiment(n, degrees, trials):
    print(f"\n=== Experiment 2: density (n = {n} nodes, {trials} random sources per point) ===")
    print(f"{'avg deg':>8} {'edges':>8} {'heap (ms)':>10} {'array (ms)':>11} {'array/heap':>11}")
    rng = random.Random(SEED + 1)
    rows = []
    for deg in degrees:
        g = random_graph(n, deg)
        sources = rng.sample(range(n), min(trials, n))
        heap_s, array_s = time_both(g, sources)
        rows.append((deg, g.num_edges(), heap_s, array_s))
        print(f"{deg:>8} {g.num_edges():>8} {fmt_ms(heap_s)} {fmt_ms(array_s)} {array_s / heap_s:10.1f}x", flush=True)
    write_csv(MAPS_DIR / "density.csv", ["avg_degree", "edges", "heap_seconds", "array_seconds"], rows)
    return rows


# ---------------------------------------------------------------------------
# Experiment 3: real campus graph
# ---------------------------------------------------------------------------
def campus_experiment(repeats):
    try:
        g = Graph.from_json()
    except FileNotFoundError:
        print("\n=== Experiment 3: skipped (data/campus_graph.json not found; run build_graph.py first) ===")
        return None

    print(f"\n=== Experiment 3: UNL campus graph ({g.num_nodes()} nodes, {g.num_edges()} edges) ===")
    print("Every pair of buildings, point-to-point query with early exit "
          f"(each timed {repeats}x, best time kept)")
    print(f"{'from':<26}{'to':<26}{'meters':>8} {'heap (ms)':>10} {'array (ms)':>11}")
    rows = []
    for a, b in itertools.combinations(sorted(g.buildings), 2):
        src, dst = g.building_node(a), g.building_node(b)
        best_heap = best_arr = math.inf
        for _ in range(repeats):
            t, (dist_h, _) = timed(shortest_path, g, src, dst, "heap")
            best_heap = min(best_heap, t)
            t, (dist_a, _) = timed(shortest_path, g, src, dst, "array")
            best_arr = min(best_arr, t)
        if not math.isclose(dist_h, dist_a, rel_tol=1e-9):
            raise AssertionError(f"Heap and array disagree for {a} -> {b}")
        rows.append((a, b, round(dist_h, 1), best_heap, best_arr))
        print(f"{a:<26}{b:<26}{dist_h:>8.1f} {fmt_ms(best_heap)} {fmt_ms(best_arr)}")

    avg_h = sum(r[3] for r in rows) / len(rows)
    avg_a = sum(r[4] for r in rows) / len(rows)
    print(f"  average: heap {avg_h * 1000:.2f} ms, array {avg_a * 1000:.2f} ms "
          f"({avg_a / avg_h:.1f}x slower)")
    write_csv(MAPS_DIR / "campus.csv", ["from", "to", "meters", "heap_seconds", "array_seconds"], rows)
    return rows


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def make_plots(scaling_rows, density_rows, show):
    try:
        import matplotlib
        if not show:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib not installed (pip install matplotlib); skipping plots. CSVs were still saved.")
        return

    MAPS_DIR.mkdir(exist_ok=True)

    # --- scaling ---
    ns = [r[0] for r in scaling_rows]
    heap = [r[2] * 1000 for r in scaling_rows]
    arr_pts = [(r[0], r[3] * 1000) for r in scaling_rows if r[3] is not None]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax in (ax1, ax2):
        ax.plot(ns, heap, "o-", label="Binary heap  O((V+E) log V)")
        if arr_pts:
            ax.plot(*zip(*arr_pts), "s-", label="Array  O(V²)")
        ax.set_xlabel("Number of nodes (V)")
        ax.set_ylabel("Time per run (ms)")
        ax.grid(True, alpha=0.3)
    ax1.set_title("Running time vs. graph size")
    ax1.legend()
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_title("Same data, log-log scale")
    fig.tight_layout()
    path = MAPS_DIR / "scaling.png"
    fig.savefig(path, dpi=150)
    print(f"  saved {path.relative_to(Path(__file__).parent)}")

    # --- density ---
    if density_rows:
        fig2, ax = plt.subplots(figsize=(6, 4.2))
        ax.plot([r[1] for r in density_rows], [r[2] * 1000 for r in density_rows], "o-", label="Binary heap")
        ax.plot([r[1] for r in density_rows], [r[3] * 1000 for r in density_rows], "s-", label="Array")
        ax.set_xlabel("Number of edges (E), V fixed")
        ax.set_ylabel("Time per run (ms)")
        ax.set_title("Running time vs. graph density")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig2.tight_layout()
        path = MAPS_DIR / "density.png"
        fig2.savefig(path, dpi=150)
        print(f"  saved {path.relative_to(Path(__file__).parent)}")

    if show:
        plt.show()


# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Benchmark Dijkstra implementations")
    parser.add_argument("--quick", action="store_true", help="small run to test the script")
    parser.add_argument("--show", action="store_true", help="open plot windows")
    args = parser.parse_args()

    if args.quick:
        sizes, trials = [100, 200, 400, 800], 2
        dens_n, dens_degrees = 300, [4, 20, 80]
        repeats = 1
    else:
        sizes, trials = [100, 250, 500, 1000, 2500, 5000, 10000], 3
        dens_n, dens_degrees = 1000, [4, 10, 25, 50, 100, 200, 400]
        repeats = 3

    scaling_rows = scaling_experiment(sizes, trials)
    density_rows = density_experiment(dens_n, dens_degrees, trials)
    campus_experiment(repeats)
    print()
    make_plots(scaling_rows, density_rows, args.show)
    print("\nDone.")


if __name__ == "__main__":
    main()
