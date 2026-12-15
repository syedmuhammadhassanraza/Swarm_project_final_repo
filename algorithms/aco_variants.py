"""Optional ACO variants."""
from __future__ import annotations
import networkx as nx
from .aco import ACOConfig, AntColonyOptimizer, CostFunction


class ElitistACO(AntColonyOptimizer):
    """Adds extra pheromone to the best-so-far route each iteration."""

    def __init__(self, graph: nx.Graph, config: ACOConfig | None = None,
                 elite_weight: float = 2.0, edge_cost: CostFunction = None):
        if elite_weight <= 0:
            raise ValueError("elite_weight must be positive")
        self.elite_weight = elite_weight
        super().__init__(graph, config, edge_cost=edge_cost) if edge_cost else super().__init__(graph, config)

    def solve(self, source, target):
        best_path = []
        best_cost = float("inf")
        history = []
        for _ in range(self.config.iterations):
            results = [self.construct_ant_path(source, target)
                       for _ in range(self.config.ants)]
            valid = [(p, c) for p, c in results if p and c < float("inf")]
            if valid:
                current = min(valid, key=lambda item: item[1])
                if current[1] < best_cost:
                    best_path, best_cost = current
            self.evaporate_pheromone()
            self.deposit_pheromone(valid)
            if best_path and best_cost > 0 and best_cost < float("inf"):
                self.deposit_pheromone([(best_path, best_cost * (1.0 / self.elite_weight))])
            history.append(best_cost)
        return {"path": best_path, "cost": best_cost,
                "convergence": history, "success": bool(best_path)}

