"""Basic Ant Colony Optimization for weighted road-network graphs."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Hashable, Callable, Any
import random
from math import asin, cos, radians, sin, sqrt
import networkx as nx

Node = Hashable
CostFunction = Callable[[Node, Node, dict[str, Any]], float]


def default_edge_cost(u: Node, v: Node, data: dict[str, Any]) -> float:
    """Relative travel-time cost; all algorithms must use the same convention."""
    if data.get("blocked", False):
        return float("inf")
    if "travel_time_s" in data:
        return max(float(data["travel_time_s"]), 1e-9)
    if "travel_time" in data:
        return max(float(data["travel_time"]), 1e-9)
    distance = max(float(data.get("length", data.get("distance", data.get("weight", 1.0)))), 1e-9)
    speed = max(float(data.get("speed_kph", data.get("speed", 30.0))), 1e-9)
    traffic = max(float(data.get("traffic_factor", data.get("traffic", 1.0))), 1e-9)
    return distance / (speed / 3.6) * traffic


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
        self._goal_estimate: dict[Node, float] = {}
        self._goal_cost: dict[Node, float] = {}
        self._initialize_edges()

    def _set_goal_estimate(self, target: Node) -> None:
        """Build a straight-line travel-time lower bound to guide ants toward the goal."""
        if target not in self.graph:
            self._goal_estimate = {}
            self._goal_cost = {}
            return
        weighted = nx.DiGraph()
        weighted.add_nodes_from(self.graph.nodes)
        for u, v in self.graph.edges():
            cost = self._get_cost(u, v)
            if cost == float("inf"):
                continue
            previous = weighted.get_edge_data(u, v)
            if previous is None or cost < previous["cost"]:
                weighted.add_edge(u, v, cost=cost)
            if not self.graph.is_directed():
                reverse_previous = weighted.get_edge_data(v, u)
                if reverse_previous is None or cost < reverse_previous["cost"]:
                    weighted.add_edge(v, u, cost=cost)
        try:
            self._goal_cost = nx.single_source_dijkstra_path_length(
                weighted.reverse(copy=False), target, weight="cost"
            )
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            self._goal_cost = {}
        target_data = self.graph.nodes[target]
        try:
            target_lat, target_lon = float(target_data["y"]), float(target_data["x"])
            speeds = [float(data.get("speed_kph", 30.0)) for _, _, data in self.graph.edges(data=True)]
            max_speed_mps = max(max(speeds, default=30.0), 1.0) / 3.6
            estimates = {}
            for node, data in self.graph.nodes(data=True):
                lat, lon = float(data["y"]), float(data["x"])
                phi1, phi2 = radians(lat), radians(target_lat)
                dphi, dlambda = radians(target_lat-lat), radians(target_lon-lon)
                h = sin(dphi/2)**2 + cos(phi1)*cos(phi2)*sin(dlambda/2)**2
                metres = 12_742_000 * asin(sqrt(max(0.0, min(1.0, h))))
                estimates[node] = metres / max_speed_mps
            self._goal_estimate = estimates
        except (KeyError, TypeError, ValueError, OverflowError):
            self._goal_estimate = {}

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
            self.costs[key] = min(self.costs.get(key, float("inf")), cost)
            self.pheromone.setdefault(key, self.config.initial_pheromone)

    def _get_cost(self, u: Node, v: Node) -> float:
        return self.costs.get(self._edge_key(u, v), float("inf"))

    def _get_pheromone(self, u: Node, v: Node) -> float:
        return self.pheromone.get(self._edge_key(u, v), self.config.initial_pheromone)

    def _valid_neighbors(self, node: Node, visited: set[Node]) -> list[Node]:
        neighbors = [n for n in self.graph.neighbors(node)
                     if n not in visited and self._get_cost(node, n) < float("inf")]
        current_goal_cost = self._goal_cost.get(node)
        if current_goal_cost is not None:
            # Keep ants on a loop-free, goal-progressing corridor while retaining
            # alternative next hops for pheromone learning.
            return [n for n in neighbors
                    if self._goal_cost.get(n, float("inf")) < current_goal_cost - 1e-9]
        return neighbors

    def transition_probabilities(self, current: Node, candidates: list[Node]) -> list[float]:
        """Return normalized ACO transition probabilities for the available neighbors."""
        weights = []
        for nxt in candidates:
            tau = max(self._get_pheromone(current, nxt), 1e-12) ** self.config.alpha
            estimated_total = self._get_cost(current, nxt) + self._goal_estimate.get(nxt, 0.0)
            eta = (1.0 / max(estimated_total, self.config.minimum_cost)) ** self.config.beta
            weights.append(tau * eta)
        total = sum(weights)
        if total <= 0 or not total < float("inf"):
            return [1.0 / len(candidates)] * len(candidates)
        return [weight / total for weight in weights]

    def _choose_next(self, current: Node, candidates: list[Node]) -> Node:
        probabilities = self.transition_probabilities(current, candidates)
        total = sum(probabilities)
        threshold = self.rng.random() * total
        running = 0.0
        for node, probability in zip(candidates, probabilities):
            running += probability
            if running >= threshold:
                return node
        return candidates[-1]

    def construct_ant_path(self, source: Node, target: Node,
                           max_steps: int | None = None,
                           trace: list[dict[str, Any]] | None = None) -> tuple[list[Node], float]:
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
            probabilities = self.transition_probabilities(current, candidates)
            nxt = self._choose_next(current, candidates)
            if trace is not None:
                trace.append({
                    "from": current,
                    "selected": nxt,
                    "options": [
                        {"node": node, "probability": probability,
                         "pheromone": self._get_pheromone(current, node),
                         "travel_time_s": self._get_cost(current, node),
                         "goal_estimate_s": self._goal_estimate.get(node, 0.0)}
                        for node, probability in zip(candidates, probabilities)
                    ],
                })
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
        self._set_goal_estimate(target)
        best_path: list[Node] = []
        best_cost = float("inf")
        history: list[float] = []
        iterations: list[dict[str, Any]] = []
        for iteration in range(self.config.iterations):
            ant0_trace: list[dict[str, Any]] = []
            ant_results = []
            for ant_id in range(self.config.ants):
                trace = ant0_trace if ant_id == 0 else None
                path, cost = self.construct_ant_path(source, target, trace=trace)
                ant_results.append({"ant": ant_id + 1, "path": path, "cost": cost,
                                    "success": bool(path), "decisions": ant0_trace if ant_id == 0 else []})
            valid = [(ant["path"], ant["cost"]) for ant in ant_results
                     if ant["success"] and ant["cost"] < float("inf")]
            if valid:
                iteration_best = min(valid, key=lambda item: item[1])
                if iteration_best[1] < best_cost:
                    best_path, best_cost = iteration_best
            before_values = list(self.pheromone.values())
            before_mean = sum(before_values) / len(before_values) if before_values else 0.0
            self.evaporate_pheromone()
            evaporated_values = list(self.pheromone.values())
            evaporated_mean = sum(evaporated_values) / len(evaporated_values) if evaporated_values else 0.0
            self.deposit_pheromone(valid)
            history.append(best_cost)
            values = list(self.pheromone.values())
            iterations.append({
                "iteration": iteration + 1,
                "ants": ant_results,
                "best_cost": best_cost,
                "valid_ants": len(valid),
                "pheromone_before": before_mean,
                "pheromone_after_evaporation": evaporated_mean,
                "evaporation_drop": before_mean - evaporated_mean,
                "deposit_rise": (sum(values) / len(values) if values else 0.0) - evaporated_mean,
                "pheromone_min": min(values, default=0.0),
                "pheromone_mean": sum(values) / len(values) if values else 0.0,
                "pheromone_max": max(values, default=0.0),
            })
        return {"path": best_path, "cost": best_cost,
                "convergence": history, "iterations": iterations,
                "success": bool(best_path)}




