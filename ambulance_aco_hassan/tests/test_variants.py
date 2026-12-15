from graph_utils import build_synthetic_graph
from aco import ACOConfig
from aco_variants import ElitistACO


def test_elitist_variant_returns_result():
    graph = build_synthetic_graph(20, 9)
    result = ElitistACO(graph, ACOConfig(ants=5, iterations=5, seed=9)).solve(0, 19)
    assert "convergence" in result
    assert len(result["convergence"]) == 5
