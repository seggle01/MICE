import argparse
import csv
import math
import statistics
from pathlib import Path

import matplotlib.pyplot as plt


DEFAULT_INPUT = Path(__file__).with_name("progress-safetypointgoal-001.csv")
CONSTRAINT_ANALYSIS_START_EPOCH = 256
REQUIRED_COLUMNS = (
    "Train/Epoch",
    "Metrics/EpRet",
    "Metrics/EpCost",
    "Eval/true_value_c",
    "Eval/estimate_value_c",
)
PLOT_PREFIXES = ("Metrics/", "Value/", "Time/", "Train/")


def read_metrics(path):
    with path.open(newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None:
            raise ValueError(f"{path} does not contain a CSV header.")

        missing = [column for column in REQUIRED_COLUMNS if column not in reader.fieldnames]
        if missing:
            raise ValueError(f"CSV is missing required columns: {', '.join(missing)}")

        plot_columns = [
            column
            for column in reader.fieldnames
            if column.startswith(PLOT_PREFIXES)
        ]
        missing_prefixes = [
            prefix.rstrip("/")
            for prefix in PLOT_PREFIXES
            if not any(column.startswith(prefix) for column in plot_columns)
        ]
        if missing_prefixes:
            raise ValueError(
                f"CSV is missing plot columns for: {', '.join(missing_prefixes)}"
            )

        rows = []
        for line_number, row in enumerate(reader, start=2):
            values = {}
            for column in dict.fromkeys((*REQUIRED_COLUMNS, *plot_columns)):
                try:
                    value = float(row[column])
                except (TypeError, ValueError):
                    raise ValueError(
                        f"Invalid numeric value for {column!r} on CSV line {line_number}."
                    ) from None
                if not math.isfinite(value):
                    raise ValueError(
                        f"Non-finite value for {column!r} on CSV line {line_number}."
                    )
                values[column] = value
            rows.append(values)

    if not rows:
        raise ValueError(f"{path} contains no data rows.")
    return rows, plot_columns


def describe(label, values):
    print(
        f"{label}: mean={statistics.fmean(values):.4f}, "
        f"min={min(values):.4f}, max={max(values):.4f}"
    )


def plot_metrics(rows, threshold, output_dir):
    epochs = [row["Train/Epoch"] for row in rows]
    returns = [row["Metrics/EpRet"] for row in rows]
    episode_costs = [row["Metrics/EpCost"] for row in rows]
    true_costs = [row["Eval/true_value_c"] for row in rows]
    estimates = [row["Eval/estimate_value_c"] for row in rows]
    biases = [estimate - true for estimate, true in zip(estimates, true_costs)]

    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(epochs, returns, label="Overall return", color="tab:blue")
    ax.set(title="Overall Return", xlabel="Training epoch", ylabel="Return")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "overall_return.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(epochs, episode_costs, label="Episode cost (Metrics/EpCost)")
    ax.axhline(
        threshold, color="tab:red", linestyle="--", label=f"Threshold ({threshold:g})"
    )
    ax.set(title="Cost Constraint (Episode Cost)", xlabel="Training epoch", ylabel="Episode cost")
    ax.grid(True, alpha=0.3)
    ax.legend()

    over_budget = [cost > threshold for cost in episode_costs]
    if any(over_budget):
        ax.scatter(
            [epoch for epoch, is_over in zip(epochs, over_budget) if is_over],
            [cost for cost, is_over in zip(episode_costs, over_budget) if is_over],
            color="tab:red",
            zorder=3,
            label="Episode cost above threshold",
        )
        ax.legend()
    fig.savefig(output_dir / "cost_constraint.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(epochs, biases, label="Estimate − true value", color="tab:purple")
    ax.axhline(0, color="black", linewidth=1, linestyle="--")
    ax.set(
        title="Estimation Bias",
        xlabel="Training epoch",
        ylabel="Bias (estimate − true value)",
    )
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "estimation_bias.png", dpi=160)
    plt.close(fig)

    return biases


def safe_plot_filename(column):
    filename = "".join(
        character if character.isalnum() or character in ("-", "_") else "_"
        for character in column
    )
    return f"{filename.strip('_')}.png"


def plot_csv_functions(rows, plot_columns, output_dir, threshold):
    epochs = [row["Train/Epoch"] for row in rows]

    for prefix in PLOT_PREFIXES:
        category_name = prefix.rstrip("/").lower()
        category_dir = output_dir / category_name
        category_dir.mkdir(parents=True, exist_ok=True)

        for column in plot_columns:
            if not column.startswith(prefix):
                continue

            values = [row[column] for row in rows]
            fig, ax = plt.subplots(figsize=(11, 5))
            ax.plot(epochs, values, label=column)
            if column == "Metrics/EpCost":
                ax.axhline(
                    threshold,
                    color="tab:red",
                    linestyle="-",
                    linewidth=1.5,
                    label=f"Cost limit ({threshold:g})",
                )
            ax.set(
                title=column,
                xlabel="Training epoch",
                ylabel=column,
            )
            ax.grid(True, alpha=0.3)
            ax.legend()
            fig.tight_layout()
            fig.savefig(category_dir / safe_plot_filename(column), dpi=160)
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate MICE safety-point-goal training metrics and generate plots."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"Input CSV (default: {DEFAULT_INPUT.name} beside this script).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=25.0,
        help="Cost constraint threshold (default: 25).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).with_name("plots"),
        help="Directory for generated plots (default: a 'plots' folder beside this script).",
    )
    args = parser.parse_args()

    if not math.isfinite(args.threshold) or args.threshold <= 0:
        parser.error("--threshold must be a positive finite number.")
    if not args.input.is_file():
        parser.error(f"Input CSV not found: {args.input}")

    rows, plot_columns = read_metrics(args.input)
    biases = plot_metrics(rows, args.threshold, args.output_dir)
    plot_csv_functions(rows, plot_columns, args.output_dir, args.threshold)

    returns = [row["Metrics/EpRet"] for row in rows]
    episode_costs = [row["Metrics/EpCost"] for row in rows]
    estimates = [row["Eval/estimate_value_c"] for row in rows]
    constraint_rows = [
        row
        for row in rows
        if row["Train/Epoch"] >= CONSTRAINT_ANALYSIS_START_EPOCH
    ]
    if not constraint_rows:
        raise ValueError(
            f"No data rows at or after epoch {CONSTRAINT_ANALYSIS_START_EPOCH} "
            "are available for cost-constraint analysis."
        )
    exceedances = [
        (row, (row["Metrics/EpCost"] - args.threshold) / args.threshold * 100)
        for row in constraint_rows
        if row["Metrics/EpCost"] > args.threshold
    ]

    print(f"Evaluated {len(rows)} rows from {args.input}")
    describe("Overall return", returns)
    describe("Episode cost", episode_costs)
    describe("True cost value", [row["Eval/true_value_c"] for row in rows])
    describe("Estimated cost value", estimates)
    describe("Estimation bias (estimate - true)", biases)
    print(f"Mean absolute estimation bias: {statistics.fmean(abs(bias) for bias in biases):.4f}")
    print(
        f"Episode cost above threshold {args.threshold:g} "
        f"from epoch {CONSTRAINT_ANALYSIS_START_EPOCH}: "
        f"{len(exceedances)}/{len(constraint_rows)} rows "
        f"({len(exceedances) / len(constraint_rows) * 100:.2f}%)"
    )
    if exceedances:
        average_percent_over = statistics.fmean(pct for _, pct in exceedances)
        print(
            f"Average percentage above threshold "
            f"(among exceeding episodes): {average_percent_over:.4f}%"
        )
        print(f"Maximum percentage above threshold: {max(pct for _, pct in exceedances):.4f}%")
    else:
        print("No episode costs exceed the threshold.")
    print(f"Plots saved to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
