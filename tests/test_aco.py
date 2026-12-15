import pytest
from environment import Environment
from algorithms.aco import ACOConfig, AntColonyOptimizer

def test_aco_returns_a_valid_route():
    graph = Environment.demo().update_traffic(600)
    result = AntColonyOptimizer(graph, ACOConfig(ants=30, iterations=60, seed=7)).solve(0, 9)
    assert result["success"]
    assert result["path"][0] == 0 and result["path"][-1] == 9
    assert len(result["convergence"]) == 60

def test_aco_unreachable_is_safe():
    graph = Environment.demo().get_graph()
    result = AntColonyOptimizer(graph).solve(0, 999)
    assert not result["success"]
    assert result["path"] == []
