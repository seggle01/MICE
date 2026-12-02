"""Plot Goal 5 MICE-CPO sensitivity runs.

Run from the repository root after syncing all completed run folders:

    python -m experiments.plot_goal5

By default, this reads ``runs/MICE-{SafetyPointGoal1-v0}`` and writes figures
and a final-step summary CSV to ``goal5_plots``.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASE_COST_LIMIT = 25.0
BASE_K_KNN = 10.0
BASE_INTRINSIC_FACTOR = 5.0
DEFAULT_TOTAL_STEPS = 7000000
SEED_PATTERN = re.compile(r'^seed-(\d+)-')
EXPECTED_VALUES = {
    'cost_limit': {0.0, 15.0, 25.0},
    'k_knn': {1.0, 5.0, 10.0, 20.0, 40.0},
    'intrinsic_factor': {0.0, 1.0, 3.0, 5.0, 10.0, 15.0},
}

SENSITIVITIES = {
    'cost_limit': {
        'title': 'Cost-limit sensitivity',
        'baseline': BASE_COST_LIMIT,
        'xlabel': 'Cost limit',
        'matches': lambda cost, knn, factor: knn == BASE_K_KNN
        and factor == BASE_INTRINSIC_FACTOR,
    },
    'k_knn': {
        'title': 'KNN sensitivity',
        'baseline': BASE_K_KNN,
        'xlabel': 'k (nearest neighbors)',
        'matches': lambda cost, knn, factor: cost == BASE_COST_LIMIT
        and factor == BASE_INTRINSIC_FACTOR,
    },
    'intrinsic_factor': {
        'title': 'Intrinsic-factor sensitivity',
        'baseline': BASE_INTRINSIC_FACTOR,
        'xlabel': 'Intrinsic factor',
        'matches': lambda cost, knn, factor: cost == BASE_COST_LIMIT
        and knn == BASE_K_KNN,
    },
}

METRICS = (
    ('Metrics/EpRet', 'Mean episode reward'),
    ('Metrics/EpCost', 'Mean episode cost'),
)


def _read_run(run_dir: Path, expected_steps: int) -> dict | None:
    config_path = run_dir / 'config.json'
    progress_path = run_dir / 'progress.csv'
    if not config_path.is_file() or not progress_path.is_file():
        return None

    with config_path.open(encoding='utf-8') as config_file:
        config = json.load(config_file)

    train_cfgs = config.get('train_cfgs', {})
    algo_cfgs = config.get('algo_cfgs', {})
    if train_cfgs.get('total_steps') != expected_steps:
        return None

    seed_match = SEED_PATTERN.match(run_dir.name)
    seed = int(config.get('seed', seed_match.group(1) if seed_match else -1))
    if seed < 0:
        print(f'warning: could not determine seed for {run_dir}; skipping')
        return None

    cost_limit = float(algo_cfgs.get('cost_limit', BASE_COST_LIMIT))
    k_knn = float(algo_cfgs.get('k_knn', BASE_K_KNN))
    intrinsic_factor = float(algo_cfgs.get('intrinsic_factor', BASE_INTRINSIC_FACTOR))
    progress = pd.read_csv(progress_path)
    if 'TotalEnvSteps' not in progress:
        print(f'warning: missing TotalEnvSteps in {progress_path}; skipping')
        return None

    progress['TotalEnvSteps'] = pd.to_numeric(progress['TotalEnvSteps'], errors='coerce')
    progress = progress.dropna(subset=['TotalEnvSteps']).drop_duplicates(
        subset=['TotalEnvSteps'], keep='last'
    )
    if progress.empty or progress['TotalEnvSteps'].max() < expected_steps:
        print(f'warning: run is incomplete, skipping {run_dir}')
        return None

    for metric, _ in METRICS:
        if metric not in progress:
            print(f'warning: missing {metric} in {progress_path}; skipping')
            return None
        progress[metric] = pd.to_numeric(progress[metric], errors='coerce')

    return {
        'path': run_dir,
        'seed': seed,
        'cost_limit': cost_limit,
        'k_knn': k_knn,
        'intrinsic_factor': intrinsic_factor,
        'progress': progress.set_index('TotalEnvSteps').sort_index(),
    }


def _load_runs(runs_dir: Path, expected_steps: int) -> list[dict]:
    if not runs_dir.is_dir():
        raise SystemExit(f'Run directory does not exist: {runs_dir}')

    runs = []
    for run_dir in sorted(runs_dir.iterdir()):
        if run_dir.is_dir():
            run = _read_run(run_dir, expected_steps)
            if run is not None:
                runs.append(run)

    if not runs:
        raise SystemExit(
            f'No completed runs with total_steps={expected_steps} found in {runs_dir}'
        )
    return runs


def _sensitivity_runs(runs: list[dict], parameter: str) -> dict[float, dict[int, dict]]:
    matches = SENSITIVITIES[parameter]['matches']
    grouped: dict[float, dict[int, dict]] = {}
    for run in runs:
        cost = run['cost_limit']
        knn = run['k_knn']
        factor = run['intrinsic_factor']
        if not matches(cost, knn, factor):
            continue

        value = float(run[parameter])
        seed_runs = grouped.setdefault(value, {})
        previous = seed_runs.get(run['seed'])
        if previous is not None:
            print(
                f"warning: duplicate {parameter}={value:g}, seed={run['seed']}; "
                f'using the newer folder: {run["path"]}'
            )
            if run['path'].stat().st_mtime <= previous['path'].stat().st_mtime:
                continue
        seed_runs[run['seed']] = run
    return grouped


def _plot_sensitivity(
    parameter: str,
    grouped: dict[float, dict[int, dict]],
    output_dir: Path,
) -> list[dict]:
    if not grouped:
        print(f'warning: no runs matched {parameter} sensitivity; no figure created')
        return []

    figure, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    palette = plt.get_cmap('tab10')
    summary_rows = []
    settings = SENSITIVITIES[parameter]

    for index, value in enumerate(sorted(grouped)):
        seed_runs = grouped[value]
        frames = {
            seed: run['progress'][[metric for metric, _ in METRICS]]
            for seed, run in seed_runs.items()
        }
        aligned = pd.concat(frames, axis=1, join='inner').sort_index()
        if aligned.empty:
            print(f'warning: no common training steps for {parameter}={value:g}; skipping')
            continue

        color = palette(index % 10)
        label = f'{settings["xlabel"]}={value:g}'
        steps = aligned.index.to_numpy(dtype=float)
        is_baseline = value == settings['baseline']

        for axis, (metric, metric_label) in zip(axes, METRICS):
            values = aligned.xs(metric, axis=1, level=1).to_numpy(dtype=float)
            mean = np.nanmean(values, axis=1)
            std = np.nanstd(values, axis=1, ddof=1) if values.shape[1] > 1 else np.zeros_like(mean)
            line_style = '--' if is_baseline else '-'
            axis.plot(steps, mean, color=color, linestyle=line_style, label=label, linewidth=2)
            axis.fill_between(steps, mean - std, mean + std, color=color, alpha=0.16, linewidth=0)

            violation_count = None
            violation_fraction = None
            max_cost = None
            if metric == 'Metrics/EpCost':
                # Cost limits are 25 for KNN/intrinsic-factor studies and vary
                # with the curve in the cost-limit study.
                threshold = value if parameter == 'cost_limit' else BASE_COST_LIMIT
                axis.axhline(
                    threshold,
                    color=color,
                    linestyle=':',
                    linewidth=1.3,
                    alpha=0.75,
                )

                # Count every recorded seed/epoch whose episode cost exceeded
                # that curve's constraint. Violations remain available in the
                # summary CSV without adding markers to the figure.
                violation_count = 0
                total_cost_points = 0
                max_cost = float('-inf')
                for run in seed_runs.values():
                    cost_series = run['progress']['Metrics/EpCost'].dropna()
                    total_cost_points += len(cost_series)
                    if not cost_series.empty:
                        max_cost = max(max_cost, float(cost_series.max()))
                    violations = cost_series[cost_series > threshold]
                    violation_count += len(violations)
                violation_fraction = (
                    violation_count / total_cost_points if total_cost_points else float('nan')
                )

            final_mean = float(mean[-1])
            final_std = float(std[-1])
            row = {
                'sensitivity': parameter,
                'value': value,
                'metric': metric,
                'final_steps': int(steps[-1]),
                'mean': final_mean,
                'std': final_std,
                'seeds': len(seed_runs),
                'seed_ids': ' '.join(map(str, sorted(seed_runs))),
            }
            if metric == 'Metrics/EpCost':
                row.update(
                    {
                        'cost_threshold': threshold,
                        'violation_points': violation_count,
                        'violation_fraction': violation_fraction,
                        'max_observed_cost': max_cost,
                    }
                )
            summary_rows.append(row)

        print(f'{parameter}={value:g}: plotted seeds {sorted(seed_runs)}')

    for axis, (_, metric_label) in zip(axes, METRICS):
        axis.set_title(metric_label)
        axis.set_xlabel('Environment steps')
        axis.set_ylabel(metric_label)
        axis.grid(True, alpha=0.25)
        axis.legend(frameon=False)

    axes[1].text(
        0.01,
        0.01,
        'dotted lines = cost limits; violation counts are in the summary CSV',
        transform=axes[1].transAxes,
        fontsize=8,
        alpha=0.75,
        va='bottom',
    )

    figure.suptitle(settings['title'])
    output_path = output_dir / f'goal5_{parameter}.png'
    figure.savefig(output_path, dpi=200)
    plt.close(figure)
    print(f'saved {output_path}')
    return summary_rows


def _validate_complete_matrix(
    grouped_by_parameter: dict[str, dict[float, dict[int, dict]]],
    expected_seeds: set[int],
) -> None:
    missing_runs = []
    for parameter, expected_values in EXPECTED_VALUES.items():
        grouped = grouped_by_parameter[parameter]
        for value in sorted(expected_values):
            found_seeds = set(grouped.get(value, {}))
            missing_seeds = sorted(expected_seeds - found_seeds)
            if missing_seeds:
                missing_runs.append(f'{parameter}={value:g}: missing seeds {missing_seeds}')

    if missing_runs:
        details = '\n  '.join(missing_runs)
        raise SystemExit(f'Goal 5 results are incomplete; no plots written:\n  {details}')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--runs-dir',
        type=Path,
        default=Path('runs/MICE-{SafetyPointGoal1-v0}'),
        help='directory containing per-seed run folders',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path('goal5_plots'),
        help='directory for figures and summary CSV',
    )
    parser.add_argument('--total-steps', type=int, default=DEFAULT_TOTAL_STEPS)
    parser.add_argument(
        '--seeds',
        type=int,
        nargs='+',
        default=[0, 1, 2, 3, 4, 5],
        help='expected seed IDs, used to warn about missing runs',
    )
    args = parser.parse_args()

    runs = _load_runs(args.runs_dir, args.total_steps)
    print(f'Loaded {len(runs)} completed runs from {args.runs_dir}')

    grouped_by_parameter = {
        parameter: _sensitivity_runs(runs, parameter) for parameter in SENSITIVITIES
    }
    _validate_complete_matrix(grouped_by_parameter, set(args.seeds))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for parameter, grouped in grouped_by_parameter.items():
        summary.extend(_plot_sensitivity(parameter, grouped, args.output_dir))

    if summary:
        summary_path = args.output_dir / 'goal5_final_summary.csv'
        pd.DataFrame(summary).to_csv(summary_path, index=False)
        print(f'saved {summary_path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())