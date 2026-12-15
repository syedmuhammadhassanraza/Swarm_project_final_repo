"""Small reproducible graph helpers for early ACO development."""
import networkx as nx
import random


def build_synthetic_graph(nodes: int = 50, seed: int = 71) -> nx.Graph:
    """Build a connected random geometric graph with road-like edge attributes."""
    if nodes < 2:
        raise ValueError("nodes must be at least 2")
    rng = random.Random(seed)
    graph = nx.random_geometric_graph(nodes, radius=0.27, seed=seed)
    # Guarantee connectivity by adding edges between components.
    components = [list(c) for c in nx.connected_components(graph)]
    for left, right in zip(components, components[1:]):
        u, v = left[0], right[0]
        graph.add_edge(u, v)
    for u, v in graph.edges():
        p1, p2 = graph.nodes[u]["pos"], graph.nodes[v]["pos"]
        distance = ((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) **  2) ** 0.5
        graph.edges[u, v].update(
            distance=max(distance * 10000, 1.0),
            speed=rng.choice([25, 30, 40, 50]),
            traffic=rng.choice([1.0, 1.1, 1.25, 1.5]),
            blocked=False
        )
    return graph
