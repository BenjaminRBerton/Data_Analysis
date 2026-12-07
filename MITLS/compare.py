#!/usr/bin/env python3
"""Standalone cross-condition comparison of completed condition aggregates."""

import argparse
import csv
import json
import re
import sys
from datetime import datetime
from itertools import groupby
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

if __package__:
    from .comparison_tasks import comparison_task_indices
else:
    from comparison_tasks import comparison_task_indices


BASE_DIR = Path(__file__).resolve().parent
AGGREGATES_DIR = BASE_DIR / 'output' / 'aggregates'
COMPARISONS_DIR = BASE_DIR / 'comparisons'

METRICS = (
    ('Total_FSM_Time_Mean', 'Total_FSM_Time_CI', 'Total FSM Time', 'seconds'),
    ('Active_Time_Mean', 'Active_Time_CI', 'Active Cognitive Time', 'seconds'),
    ('Coordination_Time_Mean', 'Coordination_Time_CI', 'Coordination Time', 'seconds'),
    ('Workload_Overall_Mean', 'Workload_Overall_CI', 'Overall Workload', 'utilization'),
    ('JAE_Data_Mean', 'JAE_Data_CI', 'Joint Activity Efficiency', 'JAE'),
)


def discover_aggregates():
    """Return every valid aggregate manifest, newest first per condition."""
    aggregates = []
    if not AGGREGATES_DIR.exists():
        return aggregates
    for manifest_path in AGGREGATES_DIR.glob('*/aggregate_*/aggregate_manifest.json'):
        try:
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError):
            continue
        condition = manifest.get('condition_name')
        summary_path = manifest_path.parent / manifest.get(
            'summary_metrics_file', 'aggregate_summary_metrics.csv'
        )
        if not isinstance(condition, str) or not summary_path.exists():
            continue
        aggregates.append({
            'condition_name': condition,
            'created_at': manifest.get('created_at', ''),
            'n_repetitions': manifest.get('n_repetitions', 0),
            'directory': manifest_path.parent,
            'summary_path': summary_path,
            'task_repetitions_path': manifest_path.parent / manifest.get(
                'task_repetition_metrics_file', 'aggregate_task_repetitions.csv'
            ),
        })
    return sorted(aggregates, key=lambda item: item['created_at'], reverse=True)


def latest_by_condition(aggregates):
    latest = {}
    for aggregate in aggregates:
        latest.setdefault(aggregate['condition_name'], aggregate)
    return latest


def print_available(aggregates):
    latest = latest_by_condition(aggregates)
    print('Available condition aggregates:')
    if not latest:
        print('  (none)')
        return
    for condition in sorted(latest):
        item = latest[condition]
        print(
            f"  {condition:<30} n={item['n_repetitions']:<4} "
            f"created={item['created_at']}"
        )
        print(f"    {item['directory']}")


def load_summary(aggregate):
    with aggregate['summary_path'].open(encoding='utf-8') as stream:
        row = next(csv.DictReader(stream), None)
    if row is None:
        raise ValueError(f"Empty summary: {aggregate['summary_path']}")
    return row


def apply_shared_jae_baseline(selected, rows):
    """Recompute JAE using one ED baseline shared by all selected conditions."""
    task_rows = []
    for aggregate in selected:
        path = aggregate['task_repetitions_path']
        if not path.exists():
            for row in rows:
                row.pop('JAE_Data_Mean', None)
                row.pop('JAE_Data_CI', None)
            return False
        with path.open(encoding='utf-8') as stream:
            for _, repetition in groupby(csv.DictReader(stream), key=lambda row: row['Source_Run']):
                tasks = list(repetition)
                task_keys = [(task['Task_Object'], task.get('Task_Value')) for task in tasks]
                task_rows.extend(tasks[index] for index in comparison_task_indices(task_keys))

    baseline = {}
    for task in task_rows:
        duration = float(task['Active_Duration'])
        key = task['Task_Object']
        baseline[key] = min(duration, baseline.get(key, duration))

    per_repetition = {}
    for task in task_rows:
        duration = float(task['Active_Duration'])
        if duration <= 0:
            continue
        key = (task['Condition_Name'], task['Source_Run'])
        per_repetition.setdefault(key, []).append(
            baseline[task['Task_Object']] / duration
        )

    by_condition = {}
    for (condition, _), values in per_repetition.items():
        if values:
            by_condition.setdefault(condition, []).append(float(np.mean(values)))

    for aggregate, row in zip(selected, rows):
        values = by_condition.get(aggregate['condition_name'], [])
        if not values:
            row.pop('JAE_Data_Mean', None)
            row.pop('JAE_Data_CI', None)
            continue
        mean = float(np.mean(values))
        ci = 0.0
        if len(values) > 1:
            ci = float(stats.sem(values) * stats.t.ppf(0.975, len(values) - 1))
        row['JAE_Data_Mean'] = str(mean)
        row['JAE_Data_CI'] = str(ci)
    return True


def create_cross_condition_figures(rows, output_dir):
    available_metrics = [
        metric for metric in METRICS
        if all(row.get(metric[0], '') not in ('', None) for row in rows)
    ]
    if not available_metrics:
        return

    figure_dir = output_dir / 'figures'
    figure_dir.mkdir(parents=True, exist_ok=True)
    n_metrics = len(available_metrics)
    fig, axes = plt.subplots(n_metrics, 1, figsize=(11, 4 * n_metrics))
    if n_metrics == 1:
        axes = [axes]
    conditions = [row['Condition_Name'] for row in rows]
    x = np.arange(len(conditions))

    for axis, (mean_key, ci_key, title, unit) in zip(axes, available_metrics):
        means = [float(row[mean_key]) for row in rows]
        cis = [float(row.get(ci_key) or 0) for row in rows]
        axis.bar(x, means, yerr=cis, capsize=6, color='steelblue',
                 edgecolor='black', alpha=0.85)
        axis.set_xticks(x)
        axis.set_xticklabels(conditions, rotation=20, ha='right')
        axis.set_ylabel(unit)
        axis.set_title(f'{title} by Condition (Mean ± 95% CI)')
        axis.grid(axis='y', alpha=0.25)

    fig.tight_layout()
    png_path = figure_dir / 'cross_condition_means.png'
    fig.savefig(png_path, dpi=300, bbox_inches='tight')
    fig.savefig(png_path.with_suffix('.eps'), format='eps', bbox_inches='tight')
    plt.close(fig)


def write_report(selected, rows, output_dir):
    report_path = output_dir / 'cross_condition_summary.txt'
    with report_path.open('w', encoding='utf-8') as report:
        report.write('CROSS-CONDITION COMPARISON\n')
        report.write('=' * 80 + '\n')
        for aggregate, row in zip(selected, rows):
            report.write(
                f"\nCondition: {aggregate['condition_name']}\n"
                f"Aggregate: {aggregate['directory']}\n"
                f"Replications: {row.get('N_Repetitions', aggregate['n_repetitions'])}\n"
            )
            for mean_key, ci_key, title, unit in METRICS:
                if row.get(mean_key, '') not in ('', None):
                    report.write(
                        f"  {title}: {float(row[mean_key]):.4f} "
                        f"± {float(row.get(ci_key) or 0):.4f} {unit}\n"
                    )
        report.write('\nFigures compare aggregate means descriptively; no inferential '
                     'between-condition test is implied.\n')
    return report_path


def main():
    parser = argparse.ArgumentParser(
        description='Compare named experimental-condition aggregates'
    )
    parser.add_argument('--list', action='store_true',
                        help='List selectable condition names and exit')
    parser.add_argument('--conditions', nargs='+',
                        help='Condition names to compare; latest aggregate is used')
    args = parser.parse_args()

    aggregates = discover_aggregates()
    available = latest_by_condition(aggregates)
    if args.list or not args.conditions:
        print_available(aggregates)
        if not args.conditions:
            print('\nLaunch with: python MITLS/compare.py --conditions NAME_A NAME_B')
        return 0

    missing = [name for name in args.conditions if name not in available]
    if missing:
        print(f"Unknown condition(s): {', '.join(missing)}", file=sys.stderr)
        print_available(aggregates)
        return 2
    if len(args.conditions) < 2:
        parser.error('select at least two conditions for cross-condition comparison')

    selected = [available[name] for name in args.conditions]
    rows = []
    for aggregate in selected:
        row = load_summary(aggregate)
        row['Condition_Name'] = aggregate['condition_name']
        rows.append(row)
    shared_jae = apply_shared_jae_baseline(selected, rows)

    timestamp = datetime.now().strftime('%Y_%m_%d_%H_%M_%S_%f')
    label = '_vs_'.join(re.sub(r'[^A-Za-z0-9_.-]+', '_', name)
                        for name in args.conditions)
    output_dir = COMPARISONS_DIR / f'{label}_{timestamp}'
    output_dir.mkdir(parents=True, exist_ok=False)
    create_cross_condition_figures(rows, output_dir)
    report_path = write_report(selected, rows, output_dir)
    if shared_jae:
        with report_path.open('a', encoding='utf-8') as report:
            report.write(
                'JAE was recomputed using a shared minimum-active-duration '
                'baseline across all selected conditions.\n'
            )

    combined_path = output_dir / 'condition_means.csv'
    fieldnames = sorted({key for row in rows for key in row})
    with combined_path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f'Cross-condition comparison saved to: {output_dir}')
    print(f'Summary: {report_path}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
