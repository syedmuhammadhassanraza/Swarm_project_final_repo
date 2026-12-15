"""Traffic-aware ACO extension with pheromone preservation/reset controls."""
from __future__ import annotations
from typing import Any
import networkx as nx
from .aco import ACOConfig, AntColonyOptimizer, CostFunction


class DynamicACO(AntColonyOptimizer):
    """Refresh edge costs after traffic changes and partially reset pheromone."""

    def __init__(self, graph: nx.Graph, config: ACOConfig | None = None,
                 edge_cost: CostFunction | None = None):
        super().__init__(graph, config, edge_cost=edge_cost) if edge_cost else super().__init__(graph, config)

    def update_environment(self, graph: nx.Graph, reset_fraction: float = 0.25) -> None:
        """Replace graph costs and reset a fraction of pheromone toward its initial value."""
        if not 0.0 <= reset_fraction <= 1.0:
            raise ValueError("reset_fraction must be between 0 and 1")
        old_pheromone = self.pheromone.copy()
        self.graph = graph.copy()
        self._initialize_edges()
        for edge, new_value in self.pheromone.items():
            old_value = old_pheromone.get(edge, self.config.initial_pheromone)
            self.pheromone[edge] = (
                (1.0 - reset_fraction) * old_value
                + reset_fraction * self.config.initial_pheromone
            )

    def reroute(self, source: Any, target: Any, graph: nx.Graph | None = None,
                reset_fraction: float = 0.25) -> dict[str, Any]:
        if graph is not None:
            self.update_environment(graph, reset_fraction)
        return self.solve(source, target)

