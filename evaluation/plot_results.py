# Install with: pip install matplotlib


"""
plot_results.py
GF-37: Create comparison tables and graphs from compare.py output.

Input:  results/experiment_results.csv
Output: results/comparison_table.csv and PNG graphs in results/plots/

Install: pip install matplotlib
Run:     python plot_results.py
"""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path


def as_float(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def as_bool(value):
    return str(value).strip().lower() in {"true", "1", "yes", "success"}


def load_results(filename):
    path = Path(filename)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run compare.py first to create experiment_results.csv."
        )
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {"algorithm", "success"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("CSV must contain at least 'algorithm' and 'success' columns.")
        records = []
        for row in reader:
            if not row.get("algorithm", "").strip():
                continue
            row["algorithm"] = row["algorithm"].strip()
            row["success"] = as_bool(row.get("success"))
            for key in ("travel_time", "path_length", "runtime", "rerouting_time"):
                row[key] = as_float(row.get(key))
            records.append(row)
    if not records:
        raise ValueError("No experiment records found in the CSV.")
    return records


def build_comparison_table(records):
    grouped = defaultdict(list)
    for row in records:
        grouped[row["algorithm"]].append(row)

    table = []
    for algorithm, runs in grouped.items():
        successful = [r for r in runs if r["success"]]

        def mean(rows, key):
            values = [r[key] for r in rows if r.get(key) is not None]
            return sum(values) / len(values) if values else None

        total = len(runs)
        count = len(successful)
        table.append({
            "algorithm": algorithm,
            "total_runs": total,
            "successful_runs": count,
            "failed_runs": total - count,
            "success_rate_percent": 100.0 * count / total if total else 0.0,
            "avg_travel_time_seconds": mean(successful, "travel_time"),
            "avg_path_length_metres": mean(successful, "path_length"),
            "avg_runtime_seconds": mean(runs, "runtime"),
            "avg_rerouting_time_seconds": mean(successful, "rerouting_time"),
        })

    table.sort(key=lambda r: (
        r["avg_travel_time_seconds"] is None,
        r["avg_travel_time_seconds"] or math.inf
    ))
    return table


def save_table(table, filename):
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "algorithm", "total_runs", "successful_runs", "failed_runs",
        "success_rate_percent", "avg_travel_time_seconds",
        "avg_path_length_metres", "avg_runtime_seconds",
        "avg_rerouting_time_seconds",
    ]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(table)
    return path


def create_bar_plot(labels, values, title, y_label, filename):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = [(label, value) for label, value in zip(labels, values) if value is not None]
    if not data:
        print(f"Skipped {title}: no valid measurements.")
        return

    names, numbers = zip(*data)
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(names, numbers)
    ax.set_title(title)
    ax.set_xlabel("Routing Algorithm")
    ax.set_ylabel(y_label)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", rotation=15)
    for bar, number in zip(bars, numbers):
        ax.annotate(
            f"{number:.3f}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 4), textcoords="offset points",
            ha="center", fontsize=8,
        )
    fig.tight_layout()
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(filename, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved graph: {filename}")


def create_all_plots(records, table, plots_dir):
    labels = [row["algorithm"] for row in table]
    plot_specs = [
        ("avg_travel_time_seconds", "Average Travel Time", "Seconds",
         "travel_time_comparison.png"),
        ("avg_path_length_metres", "Average Path Length", "Metres",
         "path_length_comparison.png"),
        ("avg_runtime_seconds", "Algorithm Execution Runtime", "Seconds",
         "runtime_comparison.png"),
        ("avg_rerouting_time_seconds", "Average Re-routing Time", "Seconds",
         "rerouting_time_comparison.png"),
        ("success_rate_percent", "Route-Finding Success Rate", "Success Rate (%)",
         "success_rate_comparison.png"),
    ]
    for key, title, unit, filename in plot_specs:
        create_bar_plot(
            labels, [row[key] for row in table], title, unit,
            Path(plots_dir) / filename
        )

    # Additional comparison: average travel time for each traffic condition.
    if any(row.get("traffic_condition") for row in records):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        groups = defaultdict(list)
        for row in records:
            condition = str(row.get("traffic_condition") or "").strip()
            if condition and row["success"] and row["travel_time"] is not None:
                groups[(row["algorithm"], condition)].append(row["travel_time"])

        if groups:
            algorithms = sorted({key[0] for key in groups})
            conditions = sorted({key[1] for key in groups})
            fig, ax = plt.subplots(figsize=(10, 5))
            width = 0.8 / len(conditions)
            positions = list(range(len(algorithms)))
            for index, condition in enumerate(conditions):
                values = []
                for algorithm in algorithms:
                    samples = groups.get((algorithm, condition), [])
                    values.append(sum(samples) / len(samples) if samples else 0)
                offsets = [
                    p - 0.4 + width / 2 + index * width for p in positions
                ]
                ax.bar(offsets, values, width=width, label=condition)
            ax.set_title("Average Travel Time by Traffic Condition")
            ax.set_xlabel("Routing Algorithm")
            ax.set_ylabel("Travel Time (seconds)")
            ax.set_xticks(positions)
            ax.set_xticklabels(algorithms, rotation=15)
            ax.legend(title="Traffic Condition")
            ax.grid(axis="y", linestyle="--", alpha=0.35)
            ax.set_axisbelow(True)
            fig.tight_layout()
            output = Path(plots_dir) / "traffic_comparison.png"
            output.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(output, dpi=200, bbox_inches="tight")
            plt.close(fig)
            print(f"Saved graph: {output}")


def main():
    parser = argparse.ArgumentParser(
        description="Compare ambulance routing algorithms using tables and plots."
    )
    parser.add_argument("--input", default="results/experiment_results.csv")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()

    records = load_results(args.input)
    table = build_comparison_table(records)
    output_dir = Path(args.output_dir)
    table_path = save_table(table, output_dir / "comparison_table.csv")
    create_all_plots(records, table, output_dir / "plots")

    print("\nComparison summary")
    for row in table:
        print(
            f"{row['algorithm']}: success {row['success_rate_percent']:.1f}%, "
            f"average travel time {row['avg_travel_time_seconds']}"
        )
    print(f"\nTable saved to: {table_path}")
    print(f"Graphs saved in: {output_dir / 'plots'}")


if __name__ == "__main__":
    main()
