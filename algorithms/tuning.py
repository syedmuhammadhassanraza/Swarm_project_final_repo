"""Simple grid-search tuning; writes the best run per parameter combination."""
import csv
from itertools import product
from .graph_utils import build_synthetic_graph
from .aco import ACOConfig, AntColonyOptimizer


def run_tuning(output_path="tuning_results.csv"):
    graph = build_synthetic_graph(50, seed=71)
    rows = []
    for alpha, beta, rho, ants in product([0.8, 1.0, 1.2], [2.0, 3.0], [0.2, 0.35], [15, 25]):
        config = ACOConfig(ants=ants, iterations=40, alpha=alpha, beta=beta,
                           rho=rho, seed=71)
        result = AntColonyOptimizer(graph, config).solve(0, 49)
        rows.append({"alpha": alpha, "beta": beta, "rho": rho, "ants": ants,
                     "best_cost": result["cost"], "success": result["success"],
                     "iterations": config.iterations})
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    results = run_tuning()
    successful = [r for r in results if r["success"]]
    best = min(successful, key=lambda r: r["best_cost"]) if successful else None
    print("Saved tuning_results.csv")
    print("Best configuration:", best)

