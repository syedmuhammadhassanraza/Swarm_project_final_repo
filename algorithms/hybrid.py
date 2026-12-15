"""Seed ant colony route search with the best discrete PSO route."""
from math import exp, isfinite, log
from random import Random
from time import perf_counter

import networkx as nx

from dijkstra_astar import road_snapshot, route_result
from pso import _pso_snapshot


def hybrid(graph, source, target, *, weight="travel_time", seed=None,
           ants=12, ant_iterations=15, alpha=1., beta=2., rho=.3):
    """Return the best route and combined PSO/ACO best-so-far history."""
    if ants < 1 or ant_iterations < 0:
        raise ValueError("ants must be positive and ant_iterations nonnegative")
    if not all(isfinite(value) and value >= 0 for value in (alpha, beta)) or not 0 <= rho <= 1:
        raise ValueError("alpha and beta must be nonnegative and rho within [0, 1]")

    started = perf_counter()
    roads = road_snapshot(graph, weight)
    incumbent, pso_history = _pso_snapshot(roads, source, target, started, seed=seed)
    if not incumbent.success or source == target or not ant_iterations:
        return incumbent, pso_history

    rng = Random(seed)
    reachable = nx.ancestors(roads, target) | {target}
    pheromone = {edge: 1.0 for edge in roads.edges}
    for u, v, _ in incumbent.edges:
        pheromone[u, v] += 2.0

    best_path, best_cost = incumbent.nodes, incumbent.travel_time_s
    history = list(pso_history)
    for _ in range(ant_iterations):
        for _ in range(ants):
            path, seen = [source], {source}
            while path[-1] != target:
                current = path[-1]
                choices = [node for node in roads.successors(current)
                           if node in reachable and node not in seen]
                if not choices:
                    break
                scores = [
                    alpha * log(pheromone[current, node])
                    - beta * log(max(roads[current][node]["seconds"], 1e-9))
                    for node in choices
                ]
                peak = max(scores)
                chosen = rng.choices(choices, weights=[exp(score - peak) for score in scores])[0]
                path.append(chosen)
                seen.add(chosen)
            if path[-1] == target:
                cost = sum(roads[u][v]["seconds"] for u, v in zip(path, path[1:]))
                if cost < best_cost:
                    best_path, best_cost = path, cost

        for edge in pheromone:
            pheromone[edge] = max(1e-12, (1 - rho) * pheromone[edge])
        for edge in zip(best_path, best_path[1:]):
            pheromone[edge] += 1.0
        history.append(best_cost)

    return route_result(roads, best_path, started), tuple(history)
