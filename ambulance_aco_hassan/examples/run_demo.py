import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from graph_utils import build_synthetic_graph
from aco import ACOConfig, AntColonyOptimizer

if __name__ == "__main__":
    graph = build_synthetic_graph(nodes=50, seed=71)
    config = ACOConfig(ants=25, iterations=60, alpha=1.0, beta=2.0,
                       rho=0.35, seed=71)
    solver = AntColonyOptimizer(graph, config)
    result = solver.solve(0, 49)
    print("ACO success:", result["success"])
    print("Route:", result["path"])
    print("Cost:", round(result["cost"], 4))
    print("Iterations:", len(result["convergence"]))
