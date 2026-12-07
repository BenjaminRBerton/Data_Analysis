"""Compare task gaze and procedure heart rate with QN-ACTR workload."""

from __future__ import annotations

import argparse
from bisect import bisect_left
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if __package__ in {None, ""}:
    sys.path.insert(0, str(ROOT))

from model_validation.condition_validation import (
    HITLS, HITLS_AOI_MAP, PROCEDURE_ORDER, _aoi_windows, _hitls_gaze_samples, _mitls_gaze_intervals,
)
from model_validation.crosscheck import _model_target_intervals
from model_validation.shared.gaze_time import MAX_FRAME_GAP_S, gaze_intervals, gaze_seconds
from model_validation.workload.physiology_figures import (
    correlation_label, pearson_r, physiology_data, workload_bars,
)
from model_validation.workload.physiology_validation import (
    TASK_KEYS, _center_task_values, _collapse, _existing_analyzer, _eye_recordings, _human_hrv, _model_recordings,
    _model_workload, _task_windows,
)

NAMED_AOIS = set(HITLS_AOI_MAP.values())
PROCEDURE_KEYS = ["condition", "procedure"]
MIN_SECONDS = 1.0
MIN_COVERAGE = 0.5


def _target_lookup(detail):
    rules = pd.read_csv(detail / "crosscheck_task_observations.csv", keep_default_na=False)
    lookup = {}
    for keys, group in rules.groupby(TASK_KEYS[1:]):
        targets = {frozenset(value.split("|")) & NAMED_AOIS for value in group["crosscheck_aoi"]}
        if len(targets) == 1:
            lookup[keys] = targets.pop()
    return lookup


def _aoi_switches(intervals):
    """Time of each direct transition between two different named AoIs."""
    return np.array([
        start for (_, previous_end, previous), (start, _, current) in zip(intervals, intervals[1:])
        if abs(start - previous_end) <= 1e-6 and previous != current
        and previous in NAMED_AOIS and current in NAMED_AOIS
    ])


def _human_fixation_events(data):
    times = data["t0_abs"] + data["ts"]
    states = data["fixation_id"]
    gaps = np.diff(times)
    adjacent = (data["fixation_observed"][:-1] & data["fixation_observed"][1:]
                & (gaps > 0) & (gaps <= MAX_FRAME_GAP_S))
    changed = states[:-1] != states[1:]
    starts = np.flatnonzero(adjacent & changed & (states[1:] > 0)) + 1
    _, first = np.unique(states[starts], return_index=True)
    starts = np.sort(starts[first])
    # An interruption or the end of the recording can censor a bout.
    boundaries = np.r_[np.flatnonzero(changed | ~adjacent), len(times) - 1]
    stops = boundaries[np.searchsorted(boundaries, starts)]
    complete = np.zeros(stops.shape, dtype=bool)
    observed = stops < len(adjacent)
    complete[observed] = adjacent[stops[observed]]
    durations = np.full(starts.shape, np.nan)
    durations[complete] = times[stops[complete] + 1] - times[starts[complete]]
    return times[starts], durations, times[:-1][adjacent], times[1:][adjacent]


def _model_fixation_events(path):
    intervals, coverage = _model_target_intervals(path)
    if coverage is None:
        return tuple(np.empty(0) for _ in range(4))
    return (
        np.array([start for start, end, _ in intervals if end > start]),
        np.array([end - start for start, end, _ in intervals if end > start]),
        np.array([coverage[0]]), np.array([coverage[1]]),
    )


def _gaze_rows(windows, unit, intervals, events, targets):
    switches = _aoi_switches(intervals)
    onsets, durations, left, right = events
    for row in windows[windows["level"].eq("task")].itertuples():
        start, end = row.window_start_s, row.window_end_s
        key = (row.procedure, row.task_object, "" if pd.isna(row.task_value) else row.task_value)
        seconds = gaze_seconds(intervals, start, end)
        named = sum(seconds.get(label, 0) for label in NAMED_AOIS)
        selected = targets.get(key)
        minimum = max(MIN_SECONDS, MIN_COVERAGE * (end - start))
        result = dict(zip(TASK_KEYS[1:], key))
        result.update(unit_id=unit, observation_id=row.observation_id, task_order=row.task_order,
                      window_start_s=start, window_end_s=end, named_gaze_s=named,
                      target_aois="|".join(sorted(selected or [])))
        if named >= minimum:
            result["switch_count"] = bisect_left(switches, end) - bisect_left(switches, start)
            if selected:
                result["target_dwell_s"] = sum(seconds.get(label, 0) for label in selected)
        lower = np.searchsorted(right, start, side="right")
        upper = np.searchsorted(left, end, side="left")
        monitored = (np.minimum(right[lower:upper], end) - np.maximum(left[lower:upper], start)).sum()
        result["fixation_monitored_s"] = monitored
        if monitored >= minimum:
            first, last = np.searchsorted(onsets, (start, end))
            result["fixation_count"] = last - first
            complete = durations[first:last]
            result["complete_fixation_count"] = np.isfinite(complete).sum()
            result["complete_fixation_s"] = np.nansum(complete)
        yield result


def _gaze_means(rows, source, *, centered=False):
    data = pd.DataFrame(rows)
    groups = data.groupby([*TASK_KEYS, "unit_id"])
    metrics = [
        ("aoi_switch_rate", "switch_count", "named_gaze_s", 60),
        ("target_dwell_pct", "target_dwell_s", "named_gaze_s", 100),
        ("fixation_rate", "fixation_count", "fixation_monitored_s", 60),
        ("fixation_duration_ms", "complete_fixation_s", "complete_fixation_count", 1000),
    ]
    units = pd.DataFrame(index=groups.size().index)
    for metric, count, exposure, factor in metrics:
        if count not in data:
            units[metric] = np.nan
            continue
        accepted = data.dropna(subset=[count])
        totals = accepted.groupby([*TASK_KEYS, "unit_id"])[[count, exposure]].sum()
        units[metric] = factor * totals[count] / totals[exposure].replace(0, np.nan)
    if centered:
        units = _center_task_values(units.reset_index(), [metric for metric, *_ in metrics])
    grouped = units.groupby(TASK_KEYS)
    return grouped.agg(**{
        f"{source}_{metric}_{suffix}": (metric, operation)
        for metric, _, _, _ in metrics for suffix, operation in [("mean", "mean"), ("n", "count")]
    }).reset_index()


def _cardiac_windows(human, endpoints):
    """Recover eligible timing windows when a pilot lacks task gaze windows."""
    existing = set(human.loc[human["level"].eq("task"), "participant"])
    extra = []
    for row in endpoints.itertuples():
        if row.participant in existing or row.endpoint != "gear_handle_up":
            continue
        path = HITLS / row.source
        if not path.is_file():
            continue
        windows = _aoi_windows(path, use_scenario_bounds=True)
        if windows and windows[0]["recording_coverage"] == "complete":
            extra.extend(dict(window, observation_id=row.source, participant=row.participant) for window in windows)
    if not extra:
        return human
    return pd.concat([human, pd.DataFrame(extra).rename(
        columns={"start_s": "window_start_s", "end_s": "window_end_s"},
    )], ignore_index=True)


def _cardiac_means(rows):
    data = pd.DataFrame(rows)
    pilot = data.groupby("unit_id")["heart_rate_bpm"]
    data["reference_bpm"] = pilot.transform("median").where(pilot.transform("size").ge(2))
    data["heart_rate_change_bpm"] = data["heart_rate_bpm"] - data["reference_bpm"]
    return data, _collapse(data, PROCEDURE_KEYS, "heart_rate_change_bpm")


def _comparison_stats(frame, specs, conditions, *, direct=False):
    stats = []
    for x, y, n_x, n_y, metric in specs:
        paired = frame.dropna(subset=[x, y])
        for condition in [*conditions, "Pooled"]:
            group = paired if condition == "Pooled" else paired[paired["condition"].eq(condition)]
            r = pearson_r(group, x, y)
            stats.append(dict(metric=metric, condition=condition, paired_cells=len(group),
                              pearson_r=r, r_squared=r**2, median_hitls_n=group[n_y].median(),
                              median_mitls_n=group[n_x].median(),
                              rmse=np.sqrt(np.mean((group[x] - group[y])**2)) if direct else np.nan))
    return stats


def _heart_rate_procedure_figure(procedures, output, *, centered=False):
    workload, cardiac = "utilization_pct_mean", "heart_rate_change_bpm_mean"
    paired = procedures.dropna(subset=[workload, cardiac])
    groups = list(paired.groupby("condition", sort=False))
    if not groups:
        return
    labels = {"ENG FAILURE DURING TAKEOFF": "Engine Failure During Takeoff", "DECLARE PANPAN": "Declare PANPAN"}
    fig, axes = plt.subplots(
        len(groups), 2, squeeze=False, sharex="col", figsize=(12, 2.15 + 0.49 * len(paired)),
        gridspec_kw={"height_ratios": [len(group) + 1 for _, group in groups]}, layout="constrained",
    )
    cardiac_limit = max(1, np.ceil(paired[cardiac].abs().max())) + 2.5
    workload_limit = max(1, paired[workload].abs().max()) * 1.38
    workload_label = ("MITLS utilization from run median (pp)" if centered
                      else "MITLS QN-ACTR overall utilization (%)")
    specs = [
        (workload, "utilization_pct_n", workload_label, "#2C638C",
         (-workload_limit if centered else 0, workload_limit), "+.2f" if centered else ".2f"),
        (cardiac, "heart_rate_change_bpm_n", "HITLS heart-rate change (bpm)", "#AB492D",
         (-cardiac_limit, cardiac_limit), "+.2f"),
    ]
    for (condition, group), (left, right) in zip(groups, axes):
        group = group.set_index("procedure")
        order = [name for name in PROCEDURE_ORDER if name in group.index]
        group = group.reindex(order)
        positions = np.arange(len(group))
        r = pearson_r(group, workload, cardiac)
        title = f"{condition}   ·   {correlation_label(r, len(group), 'procedure pairs')}"
        left.set_title(title, loc="left", fontsize=11, fontweight="bold")
        for ax, (metric, count, axis_label, color, limits, fmt) in zip((left, right), specs):
            values = group[metric].to_numpy()
            ax.barh(positions, values, height=0.42, color=color, zorder=2)
            ax.axvline(0, color="#63717A", linewidth=0.8)
            ax.set(xlim=limits, ylim=(len(group) - 0.5, -0.5))
            ax.set_yticks(positions, [labels.get(name, name.title()) for name in order] if ax is left else [])
            ax.tick_params(axis="y", length=0)
            ax.grid(axis="x", color="#E2E8EC", linewidth=0.8)
            ax.spines[["top", "right", "left"]].set_visible(False)
            for y, value, n in zip(positions, values, group[count]):
                offset = 6 if value >= 0 else -6
                ax.annotate(f"{value:{fmt}}  (n={n:.0f})", (value, y), xytext=(offset, 0),
                            textcoords="offset points", va="center", fontsize=9,
                            ha="left" if value >= 0 else "right")
            if ax in axes[-1]:
                ax.set_xlabel(axis_label)
    utilization_label = "model utilization change" if centered else "model utilization"
    fig.suptitle(f"Heart-rate change and {utilization_label} by procedure", fontsize=16, fontweight="bold")
    pooled = correlation_label(pearson_r(paired, workload, cardiac), len(paired), "procedure pairs")
    model_reference = " Model reference is the run median across eligible windows." if centered else ""
    fig.supxlabel(f"Pooled   ·   {pooled}\n"
                  "First continuous 60-second window per procedure. Heart rate is relative to each pilot’s reference.\n"
                  f"n is the number of runs or pilots contributing to the displayed mean.{model_reference}", fontsize=9)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def run_analysis(run):
    manifest = json.loads((run / "validation_manifest.json").read_text(encoding="utf-8"))["conditions"]
    eye = _existing_analyzer("hitls_eyemetrics", HITLS / "eye-tracking" / "eyemetrics.py")
    hrv = _existing_analyzer("hitls_hrv", HITLS / "HRV" / "HRV.py")
    report = (HITLS / "HRV" / "hrv_report.txt").read_text(encoding="utf-8")
    alignment, _ = json.JSONDecoder().raw_decode(report.split("\n", 1)[1])
    alignment = alignment["per_participant"]
    endpoints = pd.read_csv(run / "hitls_scenario_endpoints.csv")
    endpoints = endpoints[endpoints["participant"].isin(alignment)]
    workload_rows, cardiac_rows, human_gaze, model_gaze = [], [], [], []
    for condition, metadata in manifest.items():
        detail = run / metadata["detail_directory"]
        print(f"{condition}: extracting gaze events, utilization and heart rate", flush=True)
        model, human = (_task_windows(detail, source) for source in ("mitls", "hitls"))
        targets = _target_lookup(detail)
        workload_rows.extend(dict(condition=condition, **row)
                             for row in _model_workload(model, metadata, perceptual=True))
        cardiac_windows = _cardiac_windows(human, endpoints[endpoints["condition"].eq(condition)])
        cardiac_rows.extend(dict(condition=condition, **row)
                            for row in _human_hrv(cardiac_windows, hrv, alignment))
        for path, windows in _model_recordings(model, metadata):
            model_gaze.extend(dict(condition=condition, **row) for row in _gaze_rows(
                windows, path.name, _mitls_gaze_intervals(path), _model_fixation_events(path), targets,
            ))
        for windows, recording in _eye_recordings(human, eye):
            obs = windows["observation_id"].iloc[0]
            path = HITLS / obs.replace("/", "/scenarios/", 1)
            scenario = windows.loc[windows["level"].eq("scenario")].iloc[0]
            samples = [(t, label) for t, label in _hitls_gaze_samples(path)
                       if scenario.window_start_s <= t < scenario.window_end_s]
            human_gaze.extend(dict(condition=condition, **row) for row in _gaze_rows(
                windows, scenario.participant, gaze_intervals(samples, sampled=True),
                _human_fixation_events(recording), targets,
            ))

    output = run / "physiology_exploration"
    data_dir = physiology_data(output)
    workload = pd.DataFrame(workload_rows)
    workload[TASK_KEYS] = workload[TASK_KEYS].fillna("")
    task_workload = workload[workload["level"].eq("task")]
    tasks = _gaze_means(human_gaze, "hitls").merge(_gaze_means(model_gaze, "mitls"), on=TASK_KEYS, how="outer")
    for value in ["perceptual_pct", "utilization_pct"]:
        tasks = tasks.merge(_collapse(task_workload, TASK_KEYS, value, order=value == "utilization_pct"),
                            on=TASK_KEYS, how="outer")
    tasks = tasks.sort_values(["condition", "task_order", *TASK_KEYS[1:]])
    tasks.to_csv(data_dir / "task_attention_comparison.csv", index=False)
    pd.DataFrame([*[dict(source="HITLS", **row) for row in human_gaze],
                  *[dict(source="MITLS", **row) for row in model_gaze]]).to_csv(
        data_dir / "task_attention_observations.csv", index=False,
    )
    cardiac_observations, cardiac = _cardiac_means(cardiac_rows)
    procedures = cardiac.merge(_collapse(workload[workload["level"].eq("procedure")], PROCEDURE_KEYS,
                                         "utilization_pct"), on=PROCEDURE_KEYS)
    procedures.to_csv(data_dir / "procedure_heart_rate_comparison.csv", index=False)
    cardiac_observations.to_csv(data_dir / "procedure_heart_rate_observations.csv", index=False)
    stats = draw_attention_figures(output, tasks, procedures, list(manifest))
    stats.to_csv(data_dir / "attention_workload_statistics.csv", index=False)
    print(f"Output: {output}", flush=True)


def draw_attention_figures(output, tasks, procedures, conditions):
    _heart_rate_procedure_figure(procedures, output / "procedure_heart_rate_by_condition.png")
    workload_bars(procedures, "heart_rate_change_bpm", "HITLS change from pilot reference (bpm)",
                  output / "procedure_workload_heart_rate.png",
                  "Heart-rate change vs. overall workload in 60-second procedure windows", groups=conditions)
    stats = _comparison_stats(tasks, [
        ("perceptual_pct_mean", "hitls_aoi_switch_rate_mean", "perceptual_pct_n",
         "hitls_aoi_switch_rate_n", "workload_aoi_switch_rate"),
        ("perceptual_pct_mean", "hitls_target_dwell_pct_mean", "perceptual_pct_n",
         "hitls_target_dwell_pct_n", "workload_target_dwell"),
        ("utilization_pct_mean", "hitls_fixation_rate_mean", "utilization_pct_n",
         "hitls_fixation_rate_n", "workload_fixation_rate"),
        ("utilization_pct_mean", "hitls_fixation_duration_ms_mean", "utilization_pct_n",
         "hitls_fixation_duration_ms_n", "workload_fixation_duration"),
    ], conditions)
    stats += _comparison_stats(procedures, [
        ("utilization_pct_mean", "heart_rate_change_bpm_mean", "utilization_pct_n",
         "heart_rate_change_bpm_n", "workload_heart_rate_change"),
    ], conditions)
    stats += _comparison_stats(tasks, [
        ("mitls_aoi_switch_rate_mean", "hitls_aoi_switch_rate_mean", "mitls_aoi_switch_rate_n",
         "hitls_aoi_switch_rate_n", "agreement_aoi_switch_rate"),
        ("mitls_fixation_rate_mean", "hitls_fixation_rate_mean", "mitls_fixation_rate_n",
         "hitls_fixation_rate_n", "agreement_fixation_rate"),
        ("mitls_fixation_duration_ms_mean", "hitls_fixation_duration_ms_mean", "mitls_fixation_duration_ms_n",
         "hitls_fixation_duration_ms_n", "agreement_fixation_duration"),
    ], conditions, direct=True)
    return pd.DataFrame(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Existing three-condition validation run directory")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--figures-only", action="store_true", help="Redraw from saved comparison CSVs")
    options.add_argument("--heart-rate-figure-only", action="store_true",
                        help="Draw the labeled heart-rate figure from the existing procedure comparison CSV")
    args = parser.parse_args()
    output = args.run.resolve() / "physiology_exploration"
    data_dir = output / "data"
    if args.heart_rate_figure_only:
        _heart_rate_procedure_figure(pd.read_csv(data_dir / "procedure_heart_rate_comparison.csv"),
                                    output / "procedure_heart_rate_by_condition.png")
    elif args.figures_only:
        conditions = list(json.loads((args.run / "validation_manifest.json").read_text())["conditions"])
        draw_attention_figures(output, pd.read_csv(data_dir / "task_attention_comparison.csv"),
                               pd.read_csv(data_dir / "procedure_heart_rate_comparison.csv"), conditions)
    else:
        run_analysis(args.run.resolve())
