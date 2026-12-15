"""
metrics.py - Evaluation metrics for the ambulance route optimization project.

Standard experiment record:
{
    "algorithm": "ACO",
    "success": True,
    "travel_time": 420.5,       # seconds
    "path_length": 3500.0,      # metres
    "runtime": 0.025,           # seconds
    "rerouting_time": 0.010     # seconds (optional)
}

Uses only Python's standard library. For route calculations, the graph
must be a NetworkX/OSMnx graph with edge attributes "length" and
"travel_time" (or custom keys supplied to the functions).
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence


def average(values: Iterable[float]) -> Optional[float]:
    """Calculate the mean; return None when the input has no values."""
    values = [float(v) for v in values if v is not None]
    return sum(values) / len(values) if values else None


def success_rate(successful_runs: int, total_runs: int) -> float:
    """Calculate success rate as a percentage."""
    if successful_runs < 0 or total_runs < 0:
        raise ValueError("Run counts cannot be negative.")
    if successful_runs > total_runs:
        raise ValueError("Successful runs cannot exceed total runs.")
    return (successful_runs / total_runs * 100.0) if total_runs else 0.0


def _get_edge_value(graph: Any, u: Any, v: Any, attribute: str) -> float:
    """Read an edge attribute; choose the minimum for parallel edges."""
    data = graph.get_edge_data(u, v)
    if data is None:
        raise ValueError(f"No edge found between nodes {u!r} and {v!r}.")

    # MultiGraph/MultiDiGraph data is {edge_key: {attribute: value}}.
    if data and all(isinstance(item, Mapping) for item in data.values()):
        candidates = [
            item[attribute] for item in data.values()
            if attribute in item and item[attribute] is not None
        ]
    else:
        candidates = [data[attribute]] if attribute in data else []

    if not candidates:
        raise KeyError(
            f"Edge ({u!r}, {v!r}) has no {attribute!r} attribute."
        )

    value = min(float(item) for item in candidates)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid {attribute!r} value on edge ({u!r}, {v!r}).")
    return value


def calculate_route_measure(
    route: Sequence[Any], graph: Any, attribute: str
) -> float:
    """Sum an edge attribute along a route represented by node IDs."""
    if route is None or len(route) < 2:
        return 0.0
    return sum(
        _get_edge_value(graph, u, v, attribute)
        for u, v in zip(route[:-1], route[1:])
    )


def calculate_path_length(
    route: Sequence[Any], graph: Any, distance_key: str = "length"
) -> float:
    """Calculate route distance (OSMnx commonly stores metres in 'length')."""
    return calculate_route_measure(route, graph, distance_key)


def calculate_travel_time(
    route: Sequence[Any], graph: Any, travel_time_key: str = "travel_time"
) -> float:
    """Calculate route travel time by summing edge travel-time values."""
    return calculate_route_measure(route, graph, travel_time_key)


def record_route_result(
    algorithm: str,
    route: Optional[Sequence[Any]],
    graph: Any,
    runtime: float,
    rerouting_time: Optional[float] = None,
    distance_key: str = "length",
    travel_time_key: str = "travel_time",
    extra: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Create one standard experiment record from a route and road graph."""
    if not algorithm or not str(algorithm).strip():
        raise ValueError("algorithm must be a non-empty name.")
    if runtime < 0 or (rerouting_time is not None and rerouting_time < 0):
        raise ValueError("Runtime values cannot be negative.")

    found = route is not None and len(route) >= 2
    result = {
        "algorithm": str(algorithm),
        "success": bool(found),
        "travel_time": (
            calculate_travel_time(route, graph, travel_time_key) if found else None
        ),
        "path_length": (
            calculate_path_length(route, graph, distance_key) if found else None
        ),
        "runtime": float(runtime),
        "rerouting_time": (
            float(rerouting_time) if rerouting_time is not None else None
        ),
    }
    if extra:
        result.update(dict(extra))
    return result


def summarize_results(
    records: Iterable[Mapping[str, Any]]
) -> dict[str, dict[str, Any]]:
    """
    Summarize runs by algorithm.
    Route-quality metrics average successful runs; runtime averages all runs.
    """
    grouped = defaultdict(list)
    for record in records:
        if "algorithm" not in record:
            raise KeyError("Every result record needs an 'algorithm' field.")
        grouped[str(record["algorithm"])].append(record)

    summary = {}
    for algorithm, runs in grouped.items():
        successful = [r for r in runs if bool(r.get("success", False))]

        def values(source, key):
            return [
                float(r[key]) for r in source
                if r.get(key) is not None
            ]

        summary[algorithm] = {
            "total_runs": len(runs),
            "successful_runs": len(successful),
            "failed_runs": len(runs) - len(successful),
            "success_rate": success_rate(len(successful), len(runs)),
            "avg_travel_time": average(values(successful, "travel_time")),
            "avg_path_length": average(values(successful, "path_length")),
            "avg_runtime": average(values(runs, "runtime")),
            "avg_rerouting_time": average(values(successful, "rerouting_time")),
        }
    return summary


def compare_algorithms(
    records: Iterable[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Return one row per algorithm, sorted by average travel time (fastest first)."""
    summary = summarize_results(records)
    rows = [{"algorithm": name, **metrics} for name, metrics in summary.items()]
    return sorted(
        rows,
        key=lambda row: (
            row["avg_travel_time"] is None,
            row["avg_travel_time"] if row["avg_travel_time"] is not None else math.inf,
        ),
    )


RESULT_FIELDS = [
    "algorithm", "success", "travel_time", "path_length",
    "runtime", "rerouting_time",
]


def save_results_csv(
    records: Iterable[Mapping[str, Any]],
    filename: str | Path = "results/experiment_results.csv",
) -> Path:
    """Save individual experiment records to CSV."""
    rows = list(records)
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    extra_fields = sorted({
        key for row in rows for key in row if key not in RESULT_FIELDS
    })
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=RESULT_FIELDS + extra_fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def save_summary_csv(
    records: Iterable[Mapping[str, Any]],
    filename: str | Path = "results/metrics_summary.csv",
) -> Path:
    """Save aggregated metrics (one row per algorithm) to CSV."""
    rows = compare_algorithms(records)
    fields = [
        "algorithm", "total_runs", "successful_runs", "failed_runs",
        "success_rate", "avg_travel_time", "avg_path_length",
        "avg_runtime", "avg_rerouting_time",
    ]
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


if __name__ == "__main__":
    # Small self-test with sample data (not actual project measurements).
    sample = [
        {"algorithm": "ACO", "success": True, "travel_time": 420,
         "path_length": 3500, "runtime": 0.025, "rerouting_time": 0.010},
        {"algorithm": "ACO", "success": True, "travel_time": 440,
         "path_length": 3600, "runtime": 0.030, "rerouting_time": 0.012},
        {"algorithm": "ACO", "success": False, "travel_time": None,
         "path_length": None, "runtime": 0.020, "rerouting_time": None},
        {"algorithm": "Dijkstra", "success": True, "travel_time": 460,
         "path_length": 3700, "runtime": 0.008, "rerouting_time": 0.006},
    ]
    print("Sample comparison (illustrative data):")
    for row in compare_algorithms(sample):
        print(row)
    save_results_csv(sample)
    save_summary_csv(sample)
    print("Self-test finished. CSV files saved in results/.")
