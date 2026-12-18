"""Plot per-environment metric comparisons from algorithm progress.csv files.

Run from this directory with:
    python compare_metrics.py

Charts are written to ``comparisons/<environment>/``. Requires pandas and
matplotlib.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


FOLDER_PATTERN = re.compile(r"^(?P<algorithm>.+)-\{(?P<environment>.+)\}$")
EVAL_TRUE = "Eval/true_value_c"
EVAL_ESTIMATE = "Eval/estimate_value_c"
BIAS = "Eval/estimation_bias_c"
COMPARISON_METRICS = {
    "Train/Entropy",
    "Train/KL",
    "Train/StopIter",
    "Train/PolicyStd",
    "Train/PolicyRatio",
    "Train/PolicyRatio/Min",
    "Train/PolicyRatio/Max",
    "Train/PolicyRatio/Std",
    "Loss/Loss_reward_critic",
    "Loss/Loss_reward_critic/Delta",
    "Loss/Loss_cost_critic",
    "Loss/Loss_cost_critic/Delta",
    "Value/reward",
    "Value/cost",
    "Value/Adv",
    "Time/FPS",
    "Time/Rollout",
    "Time/Update",
    "Time/Epoch",
    "Time/Total",
}


def discover_runs(data_dir: Path) -> dict[str, list[tuple[str, Path]]]:
    """Return environment -> (algorithm, progress.csv) entries."""
    runs: dict[str, list[tuple[str, Path]]] = {}
    for folder in sorted(data_dir.iterdir()):
        if not folder.is_dir():
            continue
        match = FOLDER_PATTERN.match(folder.name)
        if not match:
            continue

        csv_files = sorted(folder.rglob("progress.csv"))
        if not csv_files:
            print(f"Warning: no progress.csv found under {folder}", file=sys.stderr)
            continue
        for csv_path in csv_files:
            runs.setdefault(match.group("environment"), []).append(
                (match.group("algorithm"), csv_path)
            )
    return runs


def display_run_name(algorithm: str, csv_path: Path) -> str:
    run_name = csv_path.parent.name
    return f"{algorithm} ({run_name})"


def plot_metric(
    environment: str,
    metric: str,
    series: list[tuple[str, str, pd.DataFrame]],
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    for algorithm, run_name, frame in series:
        x_column = "TotalEnvSteps" if "TotalEnvSteps" in frame.columns else "Train/Epoch"
        if x_column not in frame.columns:
            print(
                f"Warning: {run_name} has no TotalEnvSteps or Train/Epoch; "
                f"cannot plot {metric}",
                file=sys.stderr,
            )
            continue

        values = pd.DataFrame(
            {
                "x": pd.to_numeric(frame[x_column], errors="coerce"),
                "y": pd.to_numeric(frame[metric], errors="coerce"),
            }
        ).dropna()
        if values.empty:
            continue
        ax.plot(values["x"], values["y"], marker="o", markersize=3, label=run_name)

    ax.set_title(f"{environment}: {metric.removeprefix('Metrics/')}")
    ax.set_xlabel("Environment steps" if any(
        "TotalEnvSteps" in frame.columns for _, _, frame in series
    ) else "Training epoch")
    if metric == BIAS:
        ax.set_ylabel("Estimated − true cost value")
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    else:
        ax.set_ylabel(metric)
    ax.grid(True, alpha=0.3)
    ax.legend(title="Algorithm / run")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def make_plots(runs_by_environment: dict[str, list[tuple[str, Path]]], output_dir: Path) -> int:
    plots_created = 0
    for environment, runs in sorted(runs_by_environment.items()):
        frames: list[tuple[str, str, pd.DataFrame]] = []
        metrics: set[str] = set()
        for algorithm, csv_path in runs:
            try:
                frame = pd.read_csv(csv_path)
            except (OSError, pd.errors.ParserError, UnicodeDecodeError) as error:
                print(f"Warning: could not read {csv_path}: {error}", file=sys.stderr)
                continue

            run_name = display_run_name(algorithm, csv_path)
            frames.append((algorithm, run_name, frame))
            metrics.update(column for column in frame.columns if column.startswith("Metrics/"))
            metrics.update(COMPARISON_METRICS.intersection(frame.columns))
            if EVAL_TRUE in frame.columns:
                metrics.add(EVAL_TRUE)
            if EVAL_ESTIMATE in frame.columns:
                metrics.add(EVAL_ESTIMATE)
            if EVAL_TRUE in frame.columns and EVAL_ESTIMATE in frame.columns:
                frame[BIAS] = (
                    pd.to_numeric(frame[EVAL_ESTIMATE], errors="coerce")
                    - pd.to_numeric(frame[EVAL_TRUE], errors="coerce")
                )
                metrics.add(BIAS)

        if not frames:
            continue

        algorithms = sorted({algorithm for algorithm, _, _ in frames})
        for metric in sorted(metrics):
            available = [
                (algorithm, run_name, frame)
                for algorithm, run_name, frame in frames
                if metric in frame.columns
            ]
            covered_algorithms = sorted({algorithm for algorithm, _, _ in available})
            missing_algorithms = sorted(set(algorithms) - set(covered_algorithms))
            if missing_algorithms:
                print(
                    f"Note: {environment} / {metric} is unavailable for "
                    f"{', '.join(missing_algorithms)}",
                    file=sys.stderr,
                )

            filename = re.sub(r"[^A-Za-z0-9._-]+", "__", metric).strip("_") + ".png"
            plot_metric(
                environment,
                metric,
                available,
                output_dir / environment / filename,
            )
            plots_created += 1
    return plots_created


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare progress.csv metrics grouped by environment."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Directory containing <ALGO>-{environment} folders (default: script directory)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Chart output directory (default: <data-dir>/comparisons)",
    )
    args = parser.parse_args()
    data_dir = args.data_dir.resolve()
    output_dir = (args.output_dir or data_dir / "comparisons").resolve()

    runs_by_environment = discover_runs(data_dir)
    if not runs_by_environment:
        parser.error(f"No algorithm/environment folders with progress.csv found in {data_dir}")

    plots_created = make_plots(runs_by_environment, output_dir)
    print(f"Created {plots_created} plots in {output_dir}")


if __name__ == "__main__":
    main()
