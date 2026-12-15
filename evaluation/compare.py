"""
compare.py
-----------
Experiment runner for the ambulance route-optimization project.

Runs the available routing algorithms (ACO, PSO, Dijkstra, A*) against
multiple emergency/traffic scenarios for repeated trials, measures the
algorithm execution time, and sends results to metrics.py for evaluation.

Expected algorithm interface
----------------------------
Each algorithm is a Python callable accepting one scenario dictionary:

    def my_algorithm(scenario):
        return {
            "route": [start_node, ..., destination_node],
            "graph": scenario["graph"],       # optional if in scenario
            "rerouting_time": 0.012,           # optional, seconds
        }

Alternatively, an algorithm may return precomputed metric values:

    {
        "success": True,
        "travel_time": 420.0,       # seconds
        "path_length": 3500.0,      # metres
        "rerouting_time": 0.01,     # seconds, optional
    }

Scenario dictionaries can contain any project-specific fields, for example:
    {
        "scenario_id": "normal_traffic_01",
        "graph": road_graph,
        "start": ambulance_node,
        "incident": incident_node,
        "hospital": hospital_node,
        "traffic_condition": "normal",
    }

This module does not implement ACO/PSO/Dijkstra/A*. It calls the actual
implementations supplied by the project members.
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional

from metrics import (
    compare_algorithms,
    record_route_result,
    save_results_csv,
    save_summary_csv,
)

Algorithm = Callable[[dict[str, Any]], Mapping[str, Any]]


def _scenario_label(scenario: Mapping[str, Any], index: int) -> str:
    """Return a readable scenario ID, or generate one if not supplied."""
    return str(scenario.get("scenario_id", f"scenario_{index + 1}"))


def _make_result_record(
    algorithm_name: str,
    output: Optional[Mapping[str, Any]],
    scenario: Mapping[str, Any],
    runtime: float,
    scenario_id: str,
    run_number: int,
) -> dict[str, Any]:
    """Convert an algorithm output into the common metrics.py record format."""
    output = output or {}
    graph = output.get("graph", scenario.get("graph"))
    route = output.get("route")

    if route is not None and graph is not None:
        record = record_route_result(
            algorithm=algorithm_name,
            route=route,
            graph=graph,
            runtime=runtime,
            rerouting_time=output.get("rerouting_time"),
            distance_key=output.get("distance_key", "length"),
            travel_time_key=output.get("travel_time_key", "travel_time"),
        )
    else:
        # Algorithms may return metric values directly if they do not expose
        # a node route or if route evaluation is performed in their own module.
        record = {
            "algorithm": algorithm_name,
            "success": bool(output.get("success", False)),
            "travel_time": output.get("travel_time"),
            "path_length": output.get("path_length"),
            "runtime": runtime,
            "rerouting_time": output.get("rerouting_time"),
        }

    # Keep scenario metadata in each row so results can be filtered later.
    record["scenario_id"] = scenario_id
    record["run_number"] = run_number
    for key in ("traffic_condition", "traffic_level", "incident_id"):
        if key in scenario:
            record[key] = scenario[key]
    return record


def run_experiments(
    algorithms: Mapping[str, Algorithm],
    scenarios: Iterable[Mapping[str, Any]],
    repetitions: int = 5,
    output_dir: str | Path = "results",
    random_seed: Optional[int] = 42,
) -> list[dict[str, Any]]:
    """
    Run every algorithm on every scenario for the requested repetitions.

    Parameters
    ----------
    algorithms:
        Mapping of algorithm labels to callable functions. Example:
        {"ACO": aco.solve, "PSO": pso.solve, "Dijkstra": dijkstra.solve}.
    scenarios:
        Iterable of scenario dictionaries. Each is passed to every algorithm.
    repetitions:
        Number of repeated runs for each algorithm/scenario pair.
    output_dir:
        Folder in which raw and summarized CSV files are written.
    random_seed:
        Optional seed for Python's random module. Set to None to leave the
        random generator unchanged. Algorithm-specific random generators
        may need their own seed parameter.

    Returns
    -------
    list[dict]
        One record for every algorithm/scenario/repetition combination.
    """
    if repetitions < 1:
        raise ValueError("repetitions must be at least 1.")
    if not algorithms:
        raise ValueError("At least one algorithm function must be provided.")

    scenario_list = list(scenarios)
    if not scenario_list:
        raise ValueError("At least one scenario must be provided.")

    if random_seed is not None:
        random.seed(random_seed)

    results: list[dict[str, Any]] = []
    total_runs = len(algorithms) * len(scenario_list) * repetitions
    completed = 0

    print(
        f"Starting experiments: {len(algorithms)} algorithms x "
        f"{len(scenario_list)} scenarios x {repetitions} repetitions "
        f"= {total_runs} runs"
    )

    for scenario_index, scenario in enumerate(scenario_list):
        scenario_id = _scenario_label(scenario, scenario_index)

        for algorithm_name, algorithm_function in algorithms.items():
            for run_number in range(1, repetitions + 1):
                started = time.perf_counter()
                output: Optional[Mapping[str, Any]] = None
                error_message: Optional[str] = None

                try:
                    # The algorithm receives a shallow copy so that accidental
                    # top-level edits do not alter the original scenario.
                    output = algorithm_function(dict(scenario))
                    if not isinstance(output, Mapping):
                        raise TypeError(
                            "Algorithm must return a dictionary-like mapping."
                        )
                except Exception as error:
                    error_message = f"{type(error).__name__}: {error}"

                elapsed_seconds = time.perf_counter() - started

                if error_message is not None:
                    record = {
                        "algorithm": algorithm_name,
                        "success": False,
                        "travel_time": None,
                        "path_length": None,
                        "runtime": elapsed_seconds,
                        "rerouting_time": None,
                        "error": error_message,
                        "scenario_id": scenario_id,
                        "run_number": run_number,
                    }
                else:
                    try:
                        record = _make_result_record(
                            algorithm_name=algorithm_name,
                            output=output,
                            scenario=scenario,
                            runtime=elapsed_seconds,
                            scenario_id=scenario_id,
                            run_number=run_number,
                        )
                    except Exception as error:
                        # A malformed route or missing graph edge is recorded
                        # as a failed experiment instead of stopping all runs.
                        record = {
                            "algorithm": algorithm_name,
                            "success": False,
                            "travel_time": None,
                            "path_length": None,
                            "runtime": elapsed_seconds,
                            "rerouting_time": None,
                            "error": f"{type(error).__name__}: {error}",
                            "scenario_id": scenario_id,
                            "run_number": run_number,
                        }

                results.append(record)
                completed += 1
                status = "SUCCESS" if record["success"] else "FAILED"
                print(
                    f"[{completed}/{total_runs}] {algorithm_name} | "
                    f"{scenario_id} | run {run_number}: {status} "
                    f"({elapsed_seconds:.6f} s)"
                )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    raw_file = save_results_csv(
        results, output_path / "experiment_results.csv"
    )
    summary_file = save_summary_csv(
        results, output_path / "metrics_summary.csv"
    )

    print("\nExperiment summary:")
    for row in compare_algorithms(results):
        travel = row["avg_travel_time"]
        travel_text = f"{travel:.3f}" if travel is not None else "N/A"
        print(
            f"{row['algorithm']}: success={row['success_rate']:.1f}%, "
            f"avg travel time={travel_text}, "
            f"avg runtime={row['avg_runtime']:.6f} s"
        )

    print(f"\nRaw results saved to: {raw_file}")
    print(f"Metrics summary saved to: {summary_file}")
    return results


def main() -> None:
    """
    Command-line entry point.

    The real project should import its algorithm functions and scenario
    generator, then call run_experiments() as shown in the integration
    example below. This CLI gives setup guidance until those modules exist.
    """
    parser = argparse.ArgumentParser(
        description="Run ambulance route-optimization experiments."
    )
    parser.add_argument(
        "--repetitions", type=int, default=5,
        help="Number of runs per algorithm and scenario (default: 5)."
    )
    parser.add_argument(
        "--output-dir", default="results",
        help="Directory for CSV output (default: results)."
    )
    args = parser.parse_args()

    print("Experiment runner is ready.")
    print("Connect your group's algorithm functions and scenario generator.")
    print("Example integration:")
    print("""
from compare import run_experiments
from scenarios import get_scenarios
from aco import solve as run_aco
from pso import solve as run_pso
from dijkstra_astar import run_dijkstra, run_astar

algorithms = {
    "ACO": run_aco,
    "PSO": run_pso,
    "Dijkstra": run_dijkstra,
    "A*": run_astar,
}

scenarios = get_scenarios()
run_experiments(
    algorithms,
    scenarios,
    repetitions=5,
    output_dir="results",
)
""")
    print(
        f"Requested repetitions: {args.repetitions}; "
        f"output directory: {args.output_dir}"
    )
    print(
        "Note: the CLI does not invent or simulate project algorithms. "
        "Call run_experiments() with the real functions and scenarios."
    )


if __name__ == "__main__":
    main()
