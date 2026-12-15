import networkx as nx
from aco import ACOConfig
from aco_dynamic import DynamicACO


def graph(traffic=1.0, blocked=False):
    g = nx.Graph()
    g.add_edge(1, 2, distance=1, speed=30, traffic=traffic, blocked=blocked)
    g.add_edge(2, 3, distance=1, speed=30, traffic=traffic, blocked=blocked)
    g.add_edge(1, 3, distance=5, speed=30, traffic=1.0, blocked=False)
    return g


def test_dynamic_update_changes_costs():
    solver = DynamicACO(graph(), ACOConfig(ants=5, iterations=5, seed=1))
    old = solver._get_cost(1, 2)
    solver.update_environment(graph(traffic=3.0), reset_fraction=0.5)
    assert solver._get_cost(1, 2) > old


def test_invalid_reset_fraction():
    solver = DynamicACO(graph())
    try:
        solver.update_environment(graph(), reset_fraction=1.5)
    except ValueError:
        return
    assert False, "Expected ValueError"
