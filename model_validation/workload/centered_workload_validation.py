"""Render exploratory median-centered model workload alongside signed pilot metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from model_validation.condition_validation import HITLS
from model_validation.workload.attention_workload_validation import _gaze_means, _heart_rate_procedure_figure
from model_validation.workload.binned_cardiac_validation import KEYS as BIN_KEYS
from model_validation.workload.physiology_figures import workload_bars
from model_validation.workload.physiology_validation import (
    TASK_KEYS, _collapse, _collapse_blinks, _existing_analyzer, _eye_recordings, _human_blinks,
    _model_workload, _task_windows,
)

PROCEDURE_KEYS = ["condition", "procedure"]
UTILIZATION = "utilization_pct"


def _model_tasks(run, manifest):
    rows = []
    for condition, metadata in manifest.items():
        model = _task_windows(run / metadata["detail_directory"], "mitls")
        rows.extend(dict(condition=condition, **row) for row in _model_workload(
            model, metadata, scenario_reference=True, perceptual=True,
        ) if row["level"] == "task")
    tasks = pd.DataFrame(rows)
    tasks[TASK_KEYS] = tasks[TASK_KEYS].fillna("")
    return tasks


def _blink_observations(run, data, manifest):
    path = data / "task_blink_observations.csv"
    if not path.is_file():
        eye = _existing_analyzer("hitls_eyemetrics", HITLS / "eye-tracking" / "eyemetrics.py")
        rows = []
        for condition, metadata in manifest.items():
            print(f"{condition}: collecting task blink observations", flush=True)
            human = _task_windows(run / metadata["detail_directory"], "hitls")
            for windows, recording in _eye_recordings(human, eye):
                rows.extend(dict(condition=condition, **row) for row in _human_blinks(windows, recording))
        pd.DataFrame(rows).to_csv(path, index=False)
    observations = pd.read_csv(path)
    observations[TASK_KEYS] = observations[TASK_KEYS].fillna("")
    return observations


def centered_task_tables(run):
    """Center eligible observations within each pilot or model run before averaging."""
    manifest = json.loads((run / "validation_manifest.json").read_text(encoding="utf-8"))["conditions"]
    data = run / "physiology_exploration" / "data"
    tasks = _model_tasks(run, manifest)
    model = {}
    for metric in ("utilization_pct", "perceptual_pct"):
        values = tasks.assign(**{metric: tasks[metric] - tasks[f"scenario_reference_{metric}"]})
        model[metric] = _collapse(values, TASK_KEYS, metric)

    blinks = _blink_observations(run, data, manifest)
    gaze = pd.read_csv(data / "task_attention_observations.csv")
    gaze[TASK_KEYS] = gaze[TASK_KEYS].fillna("")
    summaries = [
        ("task_blink_comparison", [
            model["utilization_pct"], _collapse_blinks(blinks, centered=True).drop(
                columns=["blink_count", "blink_monitored_s"],
            ),
        ]),
        ("task_attention_comparison", [
            *model.values(),
            _gaze_means(gaze[gaze["source"].eq("HITLS")], "hitls", centered=True),
            _gaze_means(gaze[gaze["source"].eq("MITLS")], "mitls", centered=True),
        ]),
    ]
    for name, sources in summaries:
        path = data / f"{name}.csv"
        raw = pd.read_csv(path)
        keys = [*TASK_KEYS, "task_order"]
        if "plot_task_number" in raw:
            keys.append("plot_task_number")
        comparison = raw[keys].copy()
        comparison[TASK_KEYS] = comparison[TASK_KEYS].fillna("")
        for source in sources:
            comparison = comparison.merge(source, on=TASK_KEYS, how="left", validate="one_to_one")
        comparison.to_csv(data / f"{name}_trend.csv", index=False)

    pupil_path = data / "task_pupil_comparison_trend.csv"
    if not pupil_path.is_file():
        raw = pd.read_csv(data / "task_pupil_comparison.csv")
        raw[TASK_KEYS] = raw[TASK_KEYS].fillna("")
        _, pupil = _center_and_match(tasks, tasks["scenario_reference_utilization_pct"], raw, TASK_KEYS)
        pupil.rename(columns={
            "utilization_pct_mean": "utilization_change_pp_mean",
            "utilization_pct_n": "utilization_change_pp_n",
        }).to_csv(pupil_path, index=False)


def _within_run_reference(frame):
    by_run = frame.groupby(["condition", "unit_id"])[UTILIZATION]
    return by_run.transform("median").where(by_run.transform("size").ge(2))


def _center_and_match(model, reference, comparison, keys):
    centered = model.assign(
        model_reference_utilization_pct=reference,
        utilization_change_pp=model[UTILIZATION] - reference,
    )
    means = _collapse(centered, keys, "utilization_change_pp").rename(columns={
        "utilization_change_pp_mean": "utilization_pct_mean",
        "utilization_change_pp_n": "utilization_pct_n",
    })
    matched = comparison.drop(columns=["utilization_pct_mean", "utilization_pct_n"]).merge(
        means, on=keys, how="left", validate="one_to_one",
    )
    return centered, matched


def _draw_trend(output, data, model, reference, comparison_stem, keys, figure_stem, metric, label, title,
                description, conditions, *, changes=None):
    comparison = pd.read_csv(data / f"{comparison_stem}.csv")
    if "task_object" in keys:
        comparison[keys] = comparison[keys].fillna("")
    observations, paired = _center_and_match(model, reference, comparison, keys)
    observations.to_csv(data / f"{comparison_stem}_trend_mitls_observations.csv", index=False)
    paired.rename(columns={
        "utilization_pct_mean": "utilization_change_pp_mean",
        "utilization_pct_n": "utilization_change_pp_n",
    }).to_csv(data / f"{comparison_stem}_trend.csv", index=False)
    if figure_stem is not None:
        workload_bars(paired, metric, label, output / f"{figure_stem}_trend.png", title,
                      groups=conditions, subtitle=description, centered=True, changes=changes)
    return paired


def run_analysis(run):
    manifest = json.loads((run / "validation_manifest.json").read_text(encoding="utf-8"))["conditions"]
    conditions = list(manifest)
    output = run / "physiology_exploration"
    data = output / "data"
    rows = []
    for condition, metadata in manifest.items():
        model = _task_windows(run / metadata["detail_directory"], "mitls")
        rows.extend(dict(condition=condition, **row)
                    for row in _model_workload(model, metadata, scenario_reference=True))
    workload = pd.DataFrame(rows)
    workload[TASK_KEYS] = workload[TASK_KEYS].fillna("")
    tasks = workload[workload["level"].eq("task")]
    _draw_trend(
        output, data, tasks, tasks["scenario_reference_utilization_pct"], "task_pupil_comparison", TASK_KEYS,
        None, "pupil_change_mm", "HITLS pupil diameter change (mm)",
        "Pupil diameter change and model utilization change by task",
        "References are within-scenario medians. SmartEye pupil quality strictly greater than 50%.", conditions,
    )
    procedures = workload[workload["level"].eq("procedure")]
    title = "Heart-rate change and model utilization change by procedure"
    reference_note = "Model reference is the run median across eligible 60-second procedure windows."
    paired = _draw_trend(
        output, data, procedures, _within_run_reference(procedures), "procedure_heart_rate_comparison",
        PROCEDURE_KEYS, "procedure_workload_heart_rate", "heart_rate_change_bpm", "HITLS heart-rate change (bpm)",
        title, reference_note, conditions,
    )
    _heart_rate_procedure_figure(paired, output / "procedure_heart_rate_by_condition_trend.png", centered=True)
    heart_bins = pd.read_csv(data / "binned_heart_rate_change_bpm_mitls_observations.csv")
    changes = pd.read_csv(data / "binned_heart_rate_change_bpm_matched_changes.csv")
    _draw_trend(
        output, data, heart_bins, _within_run_reference(heart_bins), "binned_heart_rate_change_bpm_comparison",
        BIN_KEYS, "binned_heart_rate_change_bpm", "heart_rate_change_bpm", "HITLS heart-rate change (bpm)",
        "Heart-rate change and model utilization change in 30-second bins",
        "Model reference is the run median across eligible bins. Correlations use same-contributor adjacent-bin changes.",
        conditions, changes=changes,
    )
    print(f"Output: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Existing validation run with saved physiology comparisons")
    run_analysis(parser.parse_args().run.resolve())
