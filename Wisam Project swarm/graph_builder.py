"""Build a directed, keyed driving network for the twin-city study area."""
import argparse
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

import networkx as nx

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "data" / "roads.graphml.gz"
# West, south, east, north in WGS84; central urban corridor of both cities.
BBOX = (73.025, 33.59, 73.102, 33.728)
SPEEDS = {"motorway": 90, "trunk": 65, "primary": 50, "secondary": 40,
          "tertiary": 35, "residential": 25, "service": 15}


def clean_graph(graph):
    """Keep drivable topology; drop unusable lengths and assign costs in seconds."""
    if not isinstance(graph, nx.MultiDiGraph):
        raise TypeError("expected a directed multigraph")
    graph = graph.copy()
    for u, v, k, d in list(graph.edges(keys=True, data=True)):
        try:
            length = float(d["length"])
        except (KeyError, ValueError, TypeError):
            length = 0
        if not isfinite(length) or length <= 0:
            graph.remove_edge(u, v, k)
            continue
        speed = float(d["speed_kph"])
        if not isfinite(speed) or speed <= 0:
            raise ValueError(f"invalid speed on {(u,v,k)}")
        d.update(length=length, base_time_s=3.6 * length / speed)
        d["travel_time_s"] = d["base_time_s"]
    graph.remove_nodes_from(list(nx.isolates(graph)))
    if not graph:
        raise ValueError("no usable roads remain")
    return graph.subgraph(max(nx.weakly_connected_components(graph), key=len)).copy()


def build_graph(path=CACHE, bbox=BBOX):
    """Fetch OpenStreetMap with OSMnx and atomically publish a GraphML snapshot."""
    import osmnx as ox
    graph = ox.graph_from_bbox(bbox, network_type="drive", simplify=True)
    graph = ox.routing.add_edge_speeds(graph, hwy_speeds=SPEEDS, fallback=30)
    graph = clean_graph(graph)
    graph.graph.update(source="OpenStreetMap contributors", bbox_wsen=str(bbox),
                       built_utc=datetime.now(timezone.utc).isoformat())
    save_graph(graph, path)
    return graph


def save_graph(graph, path):
    import osmnx as ox
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix="".join(path.suffixes), delete=False) as out:
        temp = Path(out.name)
    try:
        ox.save_graphml(graph, filepath=temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def load_graph(path=CACHE):
    import osmnx as ox
    if not Path(path).is_file():
        raise FileNotFoundError(f"Missing {path}. Run python graph_builder.py first.")
    return ox.load_graphml(filepath=path, edge_dtypes={"base_time_s": float, "travel_time_s": float})


def demo_graph():
    """Fixed 50-node synthetic road fixture for offline solver development."""
    graph = nx.MultiDiGraph(crs="epsg:4326", source="synthetic 5 by 10 grid")
    for n in range(50):
        row, col = divmod(n, 10)
        graph.add_node(n, x=73.04 + col * .001, y=33.63 + row * .001)
    for n in graph:
        for target, length in [(n + 1, 93), (n + 10, 111)]:
            if target >= 50 or (target == n + 1 and target % 10 == 0):
                continue
            graph.add_edge(n, target, length=length, speed_kph=30, highway="residential")
            graph.add_edge(target, n, length=length, speed_kph=30, highway="residential")
    return clean_graph(graph)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=CACHE)
    args = parser.parse_args()
    roads = build_graph(args.output)
    print(f"{roads.number_of_nodes()} nodes, {roads.number_of_edges()} directed edges -> {args.output}")
