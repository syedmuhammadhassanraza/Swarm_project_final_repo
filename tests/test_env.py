import networkx as nx
import pytest
from environment import Environment
from algorithms.dijkstra_astar import astar, dijkstra

def test_demo_environment_and_baseline_routes():
    env = Environment.demo()
    graph = env.update_traffic(600)
    assert graph.number_of_nodes() == 50
    source, target = 0, 9
    d = dijkstra(graph, source, target, weight="travel_time_s")
    a = astar(graph, source, target, weight="travel_time_s")
    assert d.success and a.success
    assert d.travel_time_s == pytest.approx(a.travel_time_s)
