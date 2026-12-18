"""Compare algorithm progress.csv files for one environment."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


RETURN_COLUMN = "Metrics/EpRet"
STEP_COLUMN = "TotalEnvSteps"
EPOCH_COLUMN = "Train/Epoch"


def read_run(path):
    with path.open(newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        columns = reader.fieldnames or []
        if RETURN_COLUMN not in columns:
            raise ValueError(f"{path} does not contain {RETURN_COLUMN!r}")

        x_column = STEP_COLUMN if STEP_COLUMN in columns else EPOCH_COLUMN
        if x_column not in columns:
            raise ValueError(
                f"{path} must contain either {STEP_COLUMN!r} or {EPOCH_COLUMN!r}"
            )

        points = []
        for line_number, row in enumerate(reader, start=2):
            if not row or not row.get(x_column) or not row.get(RETURN_COLUMN):
                continue
            try:
                x_value = float(row[x_column])
                ep_return = float(row[RETURN_COLUMN])
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path}:{line_number} has invalid metric values") from error
            if math.isfinite(x_value) and math.isfinite(ep_return):
                points.append((x_value, ep_return))

    if len(points) < 2:
        raise ValueError(f"{path} needs at least two valid {RETURN_COLUMN} rows")

    points.sort(key=lambda point: point[0])
    x_values = np.asarray([point[0] for point in points], dtype=float)
    returns = np.asarray([point[1] for point in points], dtype=float)

    unique_x, inverse = np.unique(x_values, return_inverse=True)
    if len(unique_x) != len(x_values):
        sums = np.zeros(len(unique_x), dtype=float)
        counts = np.zeros(len(unique_x), dtype=int)
        np.add.at(sums, inverse, returns)
        np.add.at(counts, inverse, 1)
        x_values = unique_x
        returns = sums / counts

    if len(x_values) < 2 or x_values[-1] <= x_values[0]:
        raise ValueError(f"{path} has no positive training interval")

    auc = float(np.trapezoid(returns, x_values))
    return {
        "x": x_values,
        "returns": returns,
        "x_column": x_column,
        "last_return": float(returns[-1]),
        "last_x": float(x_values[-1]),
        "max_return": float(np.max(returns)),
        "return_auc": auc,
        "mean_return": auc / float(x_values[-1] - x_values[0]),
    }


def write_csv(path, fieldnames, rows):
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Compare EpReturn learning curves across algorithm folders."
    )
    parser.add_argument(
        "--environment",
        default="SafetyRacecarButton0-v0",
        help="Environment portion of folder names (default: %(default)s)",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Directory containing <Algorithm>-{<environment>} folders",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output directory (default: comparison_<environment> under root)",
    )
    args = parser.parse_args()

    root = args.root.resolve()
    folder_suffix = f"-{{{args.environment}}}"
    algorithm_folders = sorted(
        folder
        for folder in root.iterdir()
        if folder.is_dir() and folder.name.endswith(folder_suffix)
    )
    if not algorithm_folders:
        raise SystemExit(
            f"No algorithm folders ending in {folder_suffix!r} found under {root}"
        )

    runs = []
    x_columns = set()
    for folder in algorithm_folders:
        algorithm = folder.name[: -len(folder_suffix)]
        progress_files = sorted(folder.rglob("progress.csv"))
        if not progress_files:
            print(f"Skipping {folder.name}: no progress.csv found")
            continue
        for progress_file in progress_files:
            metrics = read_run(progress_file)
            x_columns.add(metrics["x_column"])
            runs.append(
                {
                    "algorithm": algorithm,
                    "run": str(progress_file.parent.relative_to(root)),
                    **metrics,
                }
            )

    if not runs:
        raise SystemExit(f"No usable progress.csv files found under {root}")
    if len(x_columns) != 1:
        raise SystemExit(
            "Runs use different x-axis columns; cannot compare their curves "
            f"({', '.join(sorted(x_columns))})"
        )

    x_column = x_columns.pop()
    output = args.output or root / f"comparison_{args.environment}"
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    detail_rows = [
        {
            "Algorithm": run["algorithm"],
            "Run": run["run"],
            "LastX": run["last_x"],
            "LastEpReturn": run["last_return"],
            "MaxEpReturn": run["max_return"],
            "EpReturnAUC": run["return_auc"],
            "MeanEpReturnOverTraining": run["mean_return"],
        }
        for run in runs
    ]
    detail_fields = [
        "Algorithm",
        "Run",
        "LastX",
        "LastEpReturn",
        "MaxEpReturn",
        "EpReturnAUC",
        "MeanEpReturnOverTraining",
    ]
    write_csv(output / "per_run_metrics.csv", detail_fields, detail_rows)

    algorithms = sorted({run["algorithm"] for run in runs})
    summary_rows = []
    for algorithm in algorithms:
        algorithm_runs = [run for run in runs if run["algorithm"] == algorithm]
        summary = {"Algorithm": algorithm, "RunCount": len(algorithm_runs)}
        for key, output_name in (
            ("last_return", "LastEpReturn"),
            ("max_return", "MaxEpReturn"),
            ("return_auc", "EpReturnAUC"),
            ("mean_return", "MeanEpReturnOverTraining"),
        ):
            values = np.asarray([run[key] for run in algorithm_runs], dtype=float)
            summary[f"{output_name}Mean"] = float(np.mean(values))
            summary[f"{output_name}Std"] = (
                float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            )
        summary_rows.append(summary)

    summary_fields = ["Algorithm", "RunCount"]
    for metric in (
        "LastEpReturn",
        "MaxEpReturn",
        "EpReturnAUC",
        "MeanEpReturnOverTraining",
    ):
        summary_fields.extend([f"{metric}Mean", f"{metric}Std"])
    write_csv(output / "algorithm_summary.csv", summary_fields, summary_rows)

    figure, axis = plt.subplots(figsize=(10, 6))
    for algorithm in algorithms:
        algorithm_runs = [run for run in runs if run["algorithm"] == algorithm]
        for run in algorithm_runs:
            x_plot = run["x"] / 1_000_000 if x_column == STEP_COLUMN else run["x"]
            axis.plot(x_plot, run["returns"], alpha=0.25, linewidth=1)

        start = max(run["x"][0] for run in algorithm_runs)
        end = min(run["x"][-1] for run in algorithm_runs)
        grid = np.unique(
            np.concatenate(
                [
                    run["x"][(run["x"] >= start) & (run["x"] <= end)]
                    for run in algorithm_runs
                ]
            )
        )
        if len(grid) == 0:
            continue
        aligned = np.asarray(
            [np.interp(grid, run["x"], run["returns"]) for run in algorithm_runs]
        )
        mean = np.mean(aligned, axis=0)
        x_plot = grid / 1_000_000 if x_column == STEP_COLUMN else grid
        (line,) = axis.plot(x_plot, mean, linewidth=2, label=algorithm)
        if len(algorithm_runs) > 1:
            spread = np.std(aligned, axis=0, ddof=1)
            axis.fill_between(
                x_plot,
                mean - spread,
                mean + spread,
                color=line.get_color(),
                alpha=0.15,
            )

    axis.set_title(f"EpReturn learning curves: {args.environment}")
    axis.set_xlabel(
        "Environment steps (millions)"
        if x_column == STEP_COLUMN
        else "Training epoch"
    )
    axis.set_ylabel("EpReturn")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output / "epreturn_learning_curves.png", dpi=200)
    plt.close(figure)

    figure, axes = plt.subplots(1, 3, figsize=(15, 5))
    metric_specs = [
        ("LastEpReturn", "EpReturn at final training point"),
        ("MaxEpReturn", "Maximum EpReturn"),
        ("EpReturnAUC", f"EpReturn AUC ({x_column})"),
    ]
    for axis, (metric, title) in zip(axes, metric_specs):
        means = [row[f"{metric}Mean"] for row in summary_rows]
        stds = [row[f"{metric}Std"] for row in summary_rows]
        axis.bar(algorithms, means, yerr=stds, capsize=4)
        axis.set_title(title)
        axis.tick_params(axis="x", labelrotation=35)
        axis.grid(axis="y", alpha=0.3)
    figure.suptitle(f"Algorithm comparison: {args.environment}")
    figure.tight_layout()
    figure.savefig(output / "epreturn_metric_comparison.png", dpi=200)
    plt.close(figure)

    print(f"Compared {len(runs)} runs across {len(algorithms)} algorithms.")
    print(f"x-axis: {x_column}; AUC uses trapezoidal integration over this axis.")
    print(f"Outputs: {output}")


if __name__ == "__main__":
    main()
