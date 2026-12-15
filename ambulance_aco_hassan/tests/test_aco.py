import math
from aco import ACOConfig, AntColonyOptimizer
from graph_utils import build_synthetic_graph


def small_graph():
    import networkx as nx
    g = nx.Graph()
    g.add_edge("A", "B", distance=1, speed=1, traffic=1)
    g.add_edge("B", "C", distance=1, speed=1, traffic=1)
    g.add_edge("A", "C", distance=5, speed=1, traffic=1)
    return g


def test_solver_finds_valid_route():
    result = AntColonyOptimizer(small_graph(), ACOConfig(ants=20, iterations=30, seed=2)).solve("A", "C")
    assert result["success"]
    assert result["path"][0] == "A" and result["path"][-1] == "C"
    assert math.isfinite(result["cost"])


def test_same_node_has_zero_cost():
    result = AntColonyOptimizer(small_graph()).solve("A", "A")
    assert result["path"] == ["A"]
    assert result["cost"] == 0


def test_synthetic_graph_has_50_nodes():
    g = build_synthetic_graph(50, 71)
    assert g.number_of_nodes() == 50
