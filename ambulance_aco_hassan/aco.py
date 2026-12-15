"""Basic Ant Colony Optimization for weighted road-network graphs."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Hashable, Callable, Any
import random
import networkx as nx

Node = Hashable
CostFunction = Callable[[Node, Node, dict[str, Any]], float]


def default_edge_cost(u: Node, v: Node, data: dict[str, Any]) -> float:
    """Relative travel-time cost; all algorithms must use the same convention."""
    if data.get("blocked", False):
        return float("inf")
    distance = max(float(data.get("distance", data.get("weight", 1.0))), 1e-9)
    speed = max(float(data.get("speed", 30.0)), 1e-9)
    traffic = max(float(data.get("traffic", 1.0)), 1e-9)
    return distance / speed * traffic


@dataclass
class ACOConfig:
    ants: int = 20
    iterations: int = 50
    alpha: float = 1.0
    beta: float = 2.0
    rho: float = 0.35
    q: float = 1.0
    initial_pheromone: float = 1.0
    seed: int = 42
    minimum_cost: float = 1e-9

    def validate(self) -> None:
        if self.ants < 1 or self.iterations < 1:
            raise ValueError("ants and iterations must be positive")
        if self.alpha < 0 or self.beta < 0:
            raise ValueError("alpha and beta cannot be negative")
        if not 0 <= self.rho < 1:
            raise ValueError("rho must be in [0, 1)")
        if self.q <= 0:
            raise ValueError("q must be positive")


class AntColonyOptimizer:
    """ACO solver for a NetworkX graph with non-negative edge costs."""

    def __init__(self, graph: nx.Graph, config: ACOConfig | None = None,
                 edge_cost: CostFunction = default_edge_cost):
        if graph.is_directed():
            self.graph = graph.copy()
        else:
            self.graph = graph.copy()
        self.config = config or ACOConfig()
        self.config.validate()
        self.edge_cost = edge_cost
        self.rng = random.Random(self.config.seed)
        self.pheromone: dict[tuple[Node, Node], float] = {}
        self.costs: dict[tuple[Node, Node], float] = {}
        self._initialize_edges()

    def _edge_key(self, u: Node, v: Node) -> tuple[Node, Node]:
        if self.graph.is_directed():
            return (u, v)
        return (u, v) if repr(u) <= repr(v) else (v, u)

    def _initialize_edges(self) -> None:
        self.pheromone.clear()
        self.costs.clear()
        for u, v, data in self.graph.edges(data=True):
            key = self._edge_key(u, v)
            cost = float(self.edge_cost(u, v, data))
            self.costs[key] = cost
            self.pheromone[key] = self.config.initial_pheromone

    def _get_cost(self, u: Node, v: Node) -> float:
        return self.costs.get(self._edge_key(u, v), float("inf"))

    def _get_pheromone(self, u: Node, v: Node) -> float:
        return self.pheromone.get(self._edge_key(u, v), self.config.initial_pheromone)

    def _valid_neighbors(self, node: Node, visited: set[Node]) -> list[Node]:
        return [n for n in self.graph.neighbors(node)
                if n not in visited and self._get_cost(node, n) < float("inf")]

    def _choose_next(self, current: Node, candidates: list[Node]) -> Node:
        weights = []
        for nxt in candidates:
            tau = max(self._get_pheromone(current, nxt), 1e-12) ** self.config.alpha
            eta = (1.0 / max(self._get_cost(current, nxt), self.config.minimum_cost)) ** self.config.beta
            weights.append(tau * eta)
        total = sum(weights)
        if total <= 0 or not total < float("inf"):
            return self.rng.choice(candidates)
        threshold = self.rng.random() * total
        running = 0.0
        for node, weight in zip(candidates, weights):
            running += weight
            if running >= threshold:
                return node
        return candidates[-1]

    def construct_ant_path(self, source: Node, target: Node,
                           max_steps: int | None = None) -> tuple[list[Node], float]:
        if source not in self.graph or target not in self.graph:
            return [], float("inf")
        if source == target:
            return [source], 0.0
        visited = {source}
        path = [source]
        current = source
        limit = max_steps or max(1, self.graph.number_of_nodes())
        for _ in range(limit):
            candidates = self._valid_neighbors(current, visited)
            if not candidates:
                return [], float("inf")
            nxt = self._choose_next(current, candidates)
            path.append(nxt)
            if nxt == target:
                return path, self.path_cost(path)
            visited.add(nxt)
            current = nxt
        return [], float("inf")

    def path_cost(self, path: list[Node]) -> float:
        if not path:
            return float("inf")
        return sum(self._get_cost(u, v) for u, v in zip(path, path[1:]))

    def evaporate_pheromone(self) -> None:
        for edge in self.pheromone:
            self.pheromone[edge] *= (1.0 - self.config.rho)
            self.pheromone[edge] = max(self.pheromone[edge], 1e-12)

    def deposit_pheromone(self, paths: list[tuple[list[Node], float]]) -> None:
        for path, cost in paths:
            if not path or cost <= 0 or cost == float("inf"):
                continue
            amount = self.config.q / cost
            for u, v in zip(path, path[1:]):
                key = self._edge_key(u, v)
                if key in self.pheromone:
                    self.pheromone[key] += amount

    def solve(self, source: Node, target: Node) -> dict[str, Any]:
        best_path: list[Node] = []
        best_cost = float("inf")
        history: list[float] = []
        for _ in range(self.config.iterations):
            ant_results = [self.construct_ant_path(source, target)
                           for _ in range(self.config.ants)]
            valid = [(p, c) for p, c in ant_results if p and c < float("inf")]
            if valid:
                iteration_best = min(valid, key=lambda item: item[1])
                if iteration_best[1] < best_cost:
                    best_path, best_cost = iteration_best
            self.evaporate_pheromone()
            self.deposit_pheromone(valid)
            history.append(best_cost)
        return {"path": best_path, "cost": best_cost,
                "convergence": history, "success": bool(best_path)}
