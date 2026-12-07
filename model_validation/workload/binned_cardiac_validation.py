"""Compare successive procedure-aligned cardiac bins with model utilization."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from model_validation.condition_validation import HITLS
from model_validation.workload.attention_workload_validation import _cardiac_windows
from model_validation.workload.physiology_figures import (
    BarColumn, HUMAN_COLOR, MODEL_COLOR, paired_bars, pearson_r, physiology_data, workload_bars,
)
from model_validation.workload.physiology_validation import (
    _cardiac_window_values, _collapse, _existing_analyzer, _procedure_blocks, _task_windows,
    _utilization_windows,
)

SERIES = ["condition", "procedure"]
KEYS = [*SERIES, "bin_start_s", "bin_end_s"]
METRICS = [
    ("heart_rate_change_bpm", 30, 30, "Heart-rate change (bpm)"),
    ("rmssd_ms", 60, 30, "RMSSD (ms)"),
    ("rmssd_ms", 30, 20, "RMSSD (ms, sensitivity analysis)"),
]
SWEEP_SECONDS = (5, 10, 15, 20, 30, 60)


def _procedure_bins(windows, seconds):
    """Tile the first continuous occurrence from onset, dropping incomplete bins."""
    first = _procedure_blocks(windows).drop_duplicates(["observation_id", "procedure"])
    first = first.assign(length=first["window_end_s"] - first["window_start_s"])
    bins = []
    for row in first.itertuples():
        for start in range(0, int(row.length) - seconds + 1, seconds):
            bins.append({
                "observation_id": row.observation_id, "participant": row.participant,
                "procedure": row.procedure, "bin_start_s": start, "bin_end_s": start + seconds,
                "window_start_s": row.window_start_s + start, "window_end_s": row.window_start_s + start + seconds,
            })
    return pd.DataFrame(bins, columns=[
        "observation_id", "participant", "procedure", "bin_start_s", "bin_end_s", "window_start_s", "window_end_s",
    ])


def _add_pilot_reference(heart):
    pilot = heart.groupby("unit_id")["heart_rate_bpm"]
    heart["reference_bpm"] = pilot.transform("median").where(pilot.transform("size").ge(2))
    heart["heart_rate_change_bpm"] = heart["heart_rate_bpm"] - heart["reference_bpm"]


def _statistics(paired, value):
    x, y = "utilization_pct_mean", f"{value}_mean"
    rows = []
    grouped = paired.groupby(SERIES, sort=False)
    for keys, group in grouped:
        rows.append(dict(zip(SERIES, keys), matched_bins=len(group), procedure_series=1,
                         pearson_r=pearson_r(group, x, y)))
    for scope, group in [*paired.groupby("condition", sort=False), ("Pooled", paired)]:
        series = group.groupby(SERIES)
        repeat = group[series[x].transform("size").ge(2)].copy()
        centered = repeat[[x, y]] - repeat.groupby(SERIES)[[x, y]].transform("mean")
        rows.append(dict(condition=scope, procedure="Within procedure", matched_bins=len(repeat),
                         procedure_series=len(repeat[SERIES].drop_duplicates()),
                         pearson_r=pearson_r(centered, x, y)))
    result = pd.DataFrame(rows)
    result["r_squared"] = result["pearson_r"] ** 2
    return result


def _matched_changes(model, human, value):
    """Compare consecutive bins through changes within the same pilot or model run."""
    sides = []
    for frame, metric in [(model, "utilization_pct"), (human, value)]:
        unit_keys = [*SERIES, "unit_id", "observation_id"]
        previous = frame.dropna(subset=[metric]).drop(columns="bin_start_s").rename(
            columns={"bin_end_s": "bin_start_s", metric: "previous_value"},
        )
        keys = [*unit_keys, "bin_start_s"]
        changes = frame.dropna(subset=[metric]).merge(previous[[*keys, "previous_value"]], on=keys)
        changes[metric] -= changes["previous_value"]
        sides.append(_collapse(changes, KEYS, metric))
    return sides[0].merge(sides[1], on=KEYS)


def _figure(paired, changes, value, seconds, ylabel, conditions, output):
    workload_bars(paired, value, f"HITLS {ylabel}", output,
                  f"{ylabel} and model workload in {seconds}-second procedure bins",
                  groups=conditions, changes=changes,
                  subtitle="Bars show bin means. Correlations use adjacent-bin changes from the same contributors.")


def _sweep_figure(summary, output):
    labels = {"heart_rate_change_bpm": "Heart-rate change", "rmssd_ms": "RMSSD"}
    rows = summary.assign(condition=summary["metric"].map(labels),
                          label=summary["bin_seconds"].astype(str) + " s",
                          r_squared_pct=100 * summary["same_contributor_r_squared"])
    paired_bars(rows, [
        BarColumn("same_contributor_r", "Pearson r of bin-to-bin changes", MODEL_COLOR, signed=True),
        BarColumn("r_squared_pct", "R² (%)", MODEL_COLOR, decimals=1),
        BarColumn("matched_changes", "Matched adjacent-bin changes", HUMAN_COLOR, decimals=0),
    ], output, "Cardiac measures vs. utilization across bin widths",
        subtitle="Bin-to-bin changes use the same contributors in both bins. Blank correlations have insufficient data.")


def run_analysis(run, *, resolution_sweep=False):
    manifest = json.loads((run / "validation_manifest.json").read_text(encoding="utf-8"))["conditions"]
    endpoints = pd.read_csv(run / "hitls_scenario_endpoints.csv")
    hrv = _existing_analyzer("hitls_hrv", HITLS / "HRV" / "HRV.py")
    report = (HITLS / "HRV" / "hrv_report.txt").read_text(encoding="utf-8")
    alignment = json.JSONDecoder().raw_decode(report.split("\n", 1)[1])[0]["per_participant"]
    endpoints = endpoints[endpoints["participant"].isin(alignment)]
    inputs = {}
    for condition, metadata in manifest.items():
        detail = run / metadata["detail_directory"]
        model = _task_windows(detail, "mitls")
        human = _cardiac_windows(_task_windows(detail, "hitls"), endpoints[endpoints["condition"].eq(condition)])
        inputs[condition] = (model, human, metadata)

    output = run / "physiology_exploration"
    data_dir = physiology_data(output)
    metrics = METRICS
    if resolution_sweep:
        data_dir /= "cardiac_resolution_sweep"
        metrics = [(value, seconds, 30 if seconds == 60 else 20, label)
                   for value, _, _, label in METRICS[:2] for seconds in SWEEP_SECONDS]
    data_dir.mkdir(exist_ok=True)
    summaries, coverage = [], []
    for value, seconds, min_rr_differences, label in metrics:
        model_rows, human_rows = [], []
        for condition, (model, human, metadata) in inputs.items():
            print(f"{condition}: {value} in {seconds}s bins", flush=True)
            for row, metrics in _utilization_windows(
                _procedure_bins(model, seconds), metadata, {"utilization_pct": "Overall_Utilization"},
            ):
                model_rows.append(dict(condition=condition, unit_id=row.observation_id, procedure=row.procedure,
                                       observation_id=row.observation_id,
                                       bin_start_s=row.bin_start_s, bin_end_s=row.bin_end_s, **metrics))
            for row, metrics in _cardiac_window_values(
                _procedure_bins(human, seconds), hrv, alignment, min_rr_differences=min_rr_differences,
            ):
                human_rows.append(dict(condition=condition, bin_start_s=row.bin_start_s,
                                       bin_end_s=row.bin_end_s, **metrics))
        model, human = pd.DataFrame(model_rows), pd.DataFrame(human_rows)
        if value == "heart_rate_change_bpm":
            _add_pilot_reference(human)
        merged = _collapse(model, KEYS, "utilization_pct").merge(_collapse(human, KEYS, value), on=KEYS, how="outer")
        paired = merged.dropna(subset=["utilization_pct_mean", f"{value}_mean"])
        suffix = f"_{seconds}s" if resolution_sweep or (value == "rmssd_ms" and seconds == 30) else ""
        stem = data_dir / f"binned_{value}{suffix}"
        merged.sort_values(KEYS).to_csv(stem.with_name(stem.name + "_comparison.csv"), index=False)
        human.to_csv(stem.with_name(stem.name + "_hitls_observations.csv"), index=False)
        model.to_csv(stem.with_name(stem.name + "_mitls_observations.csv"), index=False)
        changes = _matched_changes(model, human, value)
        changes.to_csv(stem.with_name(stem.name + "_matched_changes.csv"), index=False)
        if not resolution_sweep:
            _figure(paired, changes, value, seconds, label, list(manifest), output / f"{stem.name}.png")
        by_bin = _statistics(paired, value).assign(comparison="Bin means")
        by_change = []
        for scope, sample in [*changes.groupby("condition", sort=False), ("Pooled", changes)]:
            x, y = "utilization_pct_mean", f"{value}_mean"
            r = pearson_r(sample, x, y)
            by_change.append(dict(condition=scope, procedure="Within procedure", matched_bins=len(sample),
                                  procedure_series=len(sample[SERIES].drop_duplicates()),
                                  pearson_r=r, r_squared=r**2, comparison="Same-contributor bin changes"))
        summaries.append(pd.concat([by_bin, pd.DataFrame(by_change)], ignore_index=True).assign(
            metric=value, bin_seconds=seconds,
        ))
        contributor_count = f"{value}_n"
        coverage.append(dict(
            metric=value, bin_seconds=seconds, matched_bins=len(paired), matched_changes=len(changes),
            procedure_series_with_changes=len(changes[SERIES].drop_duplicates()),
            median_pilots_per_bin=paired[contributor_count].median(),
            median_model_runs_per_bin=paired["utilization_pct_n"].median(),
            median_pilots_per_change=changes[contributor_count].median(),
            median_model_runs_per_change=changes["utilization_pct_n"].median(),
            same_contributor_r=by_change[-1]["pearson_r"], same_contributor_r_squared=by_change[-1]["r_squared"],
        ))
    pd.concat(summaries, ignore_index=True).to_csv(data_dir / "binned_cardiac_statistics.csv", index=False)
    if resolution_sweep:
        summary = pd.DataFrame(coverage)
        summary.to_csv(data_dir / "resolution_summary.csv", index=False)
        _sweep_figure(summary, output / "cardiac_resolution_summary.png")
    print(f"Output: {output}")


def draw_binned_figures(output, conditions):
    data = output / "data"
    for value, seconds, _, label in METRICS:
        suffix = "_30s" if value == "rmssd_ms" and seconds == 30 else ""
        stem = f"binned_{value}{suffix}"
        _figure(pd.read_csv(data / f"{stem}_comparison.csv"),
                pd.read_csv(data / f"{stem}_matched_changes.csv"), value, seconds, label,
                conditions, output / f"{stem}.png")
    summary = data / "cardiac_resolution_sweep" / "resolution_summary.csv"
    if summary.is_file():
        _sweep_figure(pd.read_csv(summary), output / "cardiac_resolution_summary.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Existing three-condition validation run directory")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--figures-only", action="store_true", help="Redraw from saved comparison CSVs")
    options.add_argument("--resolution-sweep", action="store_true",
                        help="Compare 5, 10, 15, 20, 30 and 60 second bins")
    args = parser.parse_args()
    if args.figures_only:
        conditions = list(json.loads((args.run / "validation_manifest.json").read_text())["conditions"])
        draw_binned_figures(args.run / "physiology_exploration", conditions)
    else:
        run_analysis(args.run.resolve(), resolution_sweep=args.resolution_sweep)
