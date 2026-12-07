"""Exploratory task-aligned pupil and procedure-aligned HRV comparisons."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if __package__ in {None, ""}:
    sys.path.insert(0, str(ROOT))

from model_validation.condition_validation import HITLS, MITLS_OUTPUT
from model_validation.shared.gaze_time import MAX_FRAME_GAP_S
from model_validation.workload.physiology_figures import physiology_data, workload_bars

TASK_KEYS = ["condition", "procedure", "task_object", "task_value"]
DEFAULT_PUPIL_QUALITY_ABOVE = 0.5
MIN_PUPIL_COVERAGE = 0.5
MIN_PUPIL_SECONDS = 1.0
MIN_BLINK_COVERAGE = 0.5
MIN_BLINK_SECONDS = 1.0
RMSSD_WINDOW_S = 60.0


def _existing_analyzer(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _task_windows(detail, side):
    columns = ["level", "observation_id", "participant", "procedure", "task_object", "task_value",
               "task_order", "window_start_s", "window_end_s"]
    try:
        rows = pd.read_csv(detail / f"aoi_hierarchy_{side.lower()}.csv", usecols=columns)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=columns)
    return rows.drop_duplicates()


def _window_mean(left, right, values, start, end):
    duration = np.maximum(0, np.minimum(right, end) - np.maximum(left, start))
    good = np.isfinite(values)
    valid_time = duration[good].sum()
    return (np.dot(duration[good], values[good]) / valid_time if valid_time else np.nan,
            valid_time / (end - start))


def _procedure_blocks(window_rows):
    tasks = window_rows[window_rows["level"].eq("task")].sort_values(["observation_id", "window_start_s"])
    breaks = (
        tasks["observation_id"].ne(tasks["observation_id"].shift())
        | tasks["procedure"].ne(tasks["procedure"].shift())
        | tasks["window_start_s"].sub(tasks["window_end_s"].shift()).gt(0.002)
    )
    return tasks.groupby(breaks.cumsum(), sort=False).agg(
        observation_id=("observation_id", "first"), participant=("participant", "first"),
        procedure=("procedure", "first"), window_start_s=("window_start_s", "first"),
        window_end_s=("window_end_s", "last"),
    )


def _procedure_windows(window_rows):
    """Use the first contiguous 60-second block in each eligible procedure."""
    keys = ["observation_id", "procedure"]
    blocks = _procedure_blocks(window_rows)
    eligible = blocks[blocks["window_end_s"] - blocks["window_start_s"] >= RMSSD_WINDOW_S]
    eligible = eligible.drop_duplicates(keys).copy()
    eligible["window_end_s"] = eligible["window_start_s"] + RMSSD_WINDOW_S
    return eligible.assign(level="procedure")


def _model_recordings(window_rows, manifest):
    archive = MITLS_OUTPUT / "old_output"
    directories = (MITLS_OUTPUT, archive, *sorted(archive.glob("????_??_??")))
    for run in manifest["selected_model_runs"]:
        path = next((root / run for root in directories if (root / run).is_dir()), None)
        if path is None:
            continue
        windows = window_rows[window_rows["observation_id"].eq(run)]
        if windows.empty:
            continue
        yield path, windows


def _model_workload(window_rows, manifest, *, perceptual=False, scenario_reference=False):
    task_rows = window_rows[window_rows["level"].eq("task")]
    measured_windows = [task_rows, _procedure_windows(task_rows)]
    if scenario_reference:
        measured_windows.append(window_rows[window_rows["level"].eq("scenario")])
    window_rows = pd.concat(measured_windows, ignore_index=True)
    fields = {"utilization_pct": "Overall_Utilization"}
    if perceptual:
        fields["perceptual_pct"] = "Perceptual_SubNetwork"
    for row, measured in _utilization_windows(window_rows, manifest, fields, scenario_reference=scenario_reference):
        yield {
            "unit_id": row.observation_id, "level": row.level, "procedure": row.procedure,
            "task_object": row.task_object, "task_value": row.task_value,
            "task_order": row.task_order, **measured,
        }


def _utilization_windows(window_rows, manifest, fields, *, scenario_reference=False):
    for path, windows in _model_recordings(window_rows, manifest):
        frame = pd.read_csv(path / "workload_analyzer" / "results_mental_workload.txt", sep="\t")
        times = frame["ClockTime(s)_UtilizationValuesFrom:"].to_numpy()
        if len(times) < 2 or not np.allclose(np.diff(times), 1.0):
            continue
        values = {key: 100 * frame[column].to_numpy() for key, column in fields.items()}
        left, right = times - 0.5, times + 0.5
        reference = {}
        if scenario_reference:
            scenario = windows.loc[windows["level"].eq("scenario")].iloc[0]
            inside = (times >= scenario.window_start_s) & (times < scenario.window_end_s)
            for key, series in values.items():
                samples = series[inside & np.isfinite(series)]
                reference[f"scenario_reference_{key}"] = np.median(samples) if samples.size else np.nan
            windows = windows[~windows["level"].eq("scenario")]
        for row in windows.itertuples():
            measured = {}
            for key, series in values.items():
                value, coverage = _window_mean(left, right, series, row.window_start_s, row.window_end_s)
                if coverage >= 0.95:
                    measured[key] = value
            if "utilization_pct" in measured:
                yield row, {**measured, **reference}


def _eye_recordings(window_rows, eye, quality_above=None):
    for observation_id, windows in window_rows.groupby("observation_id"):
        if not windows["level"].eq("task").any():
            continue
        path = HITLS / observation_id.replace("/", "/scenarios/", 1)
        if not path.is_file():
            continue
        data = eye.parse_eyemetrics(path, quality_threshold=quality_above)
        if data is None or len(data["ts"]) < 2:
            continue
        yield windows, data


def _human_pupil(windows, data, quality_above=None):
    times = data["t0_abs"] + data["ts"]
    values = data["pupil_mm"].copy()
    values[(data["blink_id"] != 0) | (values <= 0) | ~np.isfinite(values)] = np.nan
    if quality_above is not None:
        values[data["quality"] <= quality_above] = np.nan
    reference = windows[windows["level"].eq("scenario")].iloc[0]
    inside = (times >= reference.window_start_s) & (times < reference.window_end_s)
    if not np.isfinite(values[inside]).any():
        return
    center = np.nanmedian(values[inside])
    right = times[:-1] + np.minimum(np.diff(times), MAX_FRAME_GAP_S)
    for row in windows[windows["level"].eq("task")].itertuples():
        value, coverage = _window_mean(times[:-1], right, values[:-1],
                                       row.window_start_s, row.window_end_s)
        if coverage >= MIN_PUPIL_COVERAGE and coverage * (
            row.window_end_s - row.window_start_s
        ) >= MIN_PUPIL_SECONDS:
            yield {
                "unit_id": row.participant, "procedure": row.procedure,
                "task_object": row.task_object, "task_value": row.task_value,
                "pupil_change_mm": value - center, "pupil_coverage": coverage,
            }


def _human_blinks(windows, data):
    """Count detected blink onsets per observed minute of each task."""
    observed = data["blink_observed"]
    times = data["t0_abs"] + data["ts"][observed]
    if times.size < 2:
        return
    states = data["blink_id"][observed]
    gaps = np.diff(times)
    changes = (states[1:] > 0) & (states[1:] != states[:-1]) & (gaps <= MAX_FRAME_GAP_S)
    _, first = np.unique(states[1:][changes], return_index=True)
    onsets = np.sort(times[1:][changes][first])
    left = times[:-1]
    right = left + np.minimum(gaps, MAX_FRAME_GAP_S)
    for row in windows[windows["level"].eq("task")].itertuples():
        start, end = row.window_start_s, row.window_end_s
        monitored_seconds = np.maximum(0, np.minimum(right, end) - np.maximum(left, start)).sum()
        if monitored_seconds < MIN_BLINK_SECONDS or monitored_seconds < MIN_BLINK_COVERAGE * (end - start):
            continue
        count = np.searchsorted(onsets, end) - np.searchsorted(onsets, start)
        yield {
            "unit_id": row.participant, "procedure": row.procedure,
            "task_object": row.task_object, "task_value": row.task_value,
            "blink_count": count, "blink_monitored_s": monitored_seconds,
        }


def _human_hrv(window_rows, hrv, alignment):
    for row, measurements in _cardiac_window_values(_procedure_windows(window_rows), hrv, alignment):
        if np.isfinite(measurements["rmssd_ms"]):
            yield measurements


def _cardiac_window_values(window_rows, hrv, alignment, *, min_rr_differences=30):
    for pid, windows in window_rows.groupby("participant"):
        sync = alignment.get(pid, {})
        origin = sync.get("hrv_start_unix")
        rr_files = sorted((HITLS / pid).glob("HRV_*.txt"))
        if origin is None or sync.get("n_sync_points", 0) < 2 or len(rr_files) != 1:
            continue
        rr = hrv.load_rr_intervals(str(rr_files[0]))
        peaks = hrv.rr_to_peak_times_ms(rr) / 1000.0 + origin
        valid = (rr >= 200) & (rr <= 3000)
        for row in windows.itertuples():
            start, end = row.window_start_s, row.window_end_s
            if start < peaks[0] or end > peaks[-1]:
                continue
            inside = (peaks[1:] <= end) & (peaks[:-1] >= start)
            usable = inside & valid
            if rr[usable].sum() < 800 * (end - start):
                continue
            consecutive = usable[:-1] & usable[1:]
            difference_count = int(consecutive.sum())
            rmssd = np.sqrt(np.mean(np.diff(rr)[consecutive] ** 2)) if difference_count >= min_rr_differences else np.nan
            yield row, {
                "unit_id": pid, "procedure": row.procedure, "rmssd_ms": rmssd,
                "heart_rate_bpm": 60_000 / rr[usable].mean(), "observation_id": row.observation_id,
                "window_start_s": start, "window_end_s": end, "valid_rr_count": int(usable.sum()),
                "valid_rr_seconds": rr[usable].sum() / 1000,
                "valid_rr_differences": difference_count,
            }


def _collapse(frame, keys, value, order=False):
    by_unit = frame.groupby([*keys, "unit_id"], sort=False, as_index=False).mean(numeric_only=True)
    metrics = {f"{value}_mean": (value, "mean"), f"{value}_n": (value, "count")}
    if order:
        metrics["task_order"] = ("task_order", "median")
    if "pupil_coverage" in by_unit:
        metrics["mean_pupil_coverage"] = ("pupil_coverage", "mean")
    return by_unit.groupby(keys, sort=False, as_index=False).agg(**metrics)


def _center_task_values(units, metrics):
    grouped = units.groupby(["condition", "unit_id"])[metrics]
    references = grouped.transform("median").where(grouped.transform("count").ge(2))
    return units.assign(**(units[metrics] - references))


def _collapse_blinks(frame, *, centered=False):
    """Pool repeat occurrences within a pilot and then weight pilots equally."""
    keys = [*TASK_KEYS, "unit_id"]
    units = frame.groupby(keys, as_index=False)[["blink_count", "blink_monitored_s"]].sum()
    units["blink_rate_per_min"] = 60 * units["blink_count"] / units["blink_monitored_s"]
    if centered:
        units = _center_task_values(units, ["blink_rate_per_min"])
    return units.groupby(TASK_KEYS, as_index=False).agg(
        blink_rate_per_min_mean=("blink_rate_per_min", "mean"),
        blink_rate_per_min_n=("blink_rate_per_min", "count"),
        blink_count=("blink_count", "sum"),
        blink_monitored_s=("blink_monitored_s", "sum"),
    )


def _match_task_means(workload_means, human_means):
    comparison = workload_means.merge(human_means, on=TASK_KEYS).sort_values(
        ["condition", "task_order", *TASK_KEYS[1:]]
    )
    comparison["plot_task_number"] = comparison.groupby("condition").cumcount() + 1
    return comparison


def _with_tarc_allocations(frame, run, pairs):
    """Retain the pooled TARC observations and add verified allocation labels."""
    if not pairs or frame.empty:
        return frame
    audit = pd.read_csv(run / "allocation_verification.csv", usecols=["tarc", "participant", "status"])
    labels = audit[audit["status"].eq("paired")].drop_duplicates("participant").set_index("participant")["tarc"]
    tarc = frame[frame["condition"].eq("TARC")].copy()
    pilots = tarc["unit_id"].map(pairs).fillna(tarc["unit_id"])
    tarc["condition"] = pilots.map(labels)
    return pd.concat([frame, tarc.dropna(subset=["condition"])], ignore_index=True)


def _write_comparison(frame, name, data_dir, manifest):
    fixed = frame["condition"].isin(manifest)
    frame[fixed].to_csv(data_dir / name, index=False)
    if (~fixed).any():
        frame[~fixed].to_csv(data_dir / f"tarc_allocations_{name}", index=False)
    return frame[fixed]


def run_exploration(run: Path, *, pupil_quality_above: float | None = None, blink_only: bool = False) -> None:
    if pupil_quality_above is not None and not 0 <= pupil_quality_above < 1:
        raise ValueError("Pupil quality threshold must be in [0, 1)")
    validation = json.loads((run / "validation_manifest.json").read_text(encoding="utf-8"))
    manifest = validation["conditions"]
    pairs = validation.get("tarc_model_pilot_pairs", {})
    eye = _existing_analyzer("hitls_eyemetrics", HITLS / "eye-tracking" / "eyemetrics.py")
    include_blinks = pupil_quality_above is None
    quality = DEFAULT_PUPIL_QUALITY_ABOVE if pupil_quality_above is None else pupil_quality_above
    include_hrv = include_blinks and not blink_only
    if include_hrv:
        hrv = _existing_analyzer("hitls_hrv", HITLS / "HRV" / "HRV.py")
        report = (HITLS / "HRV" / "hrv_report.txt").read_text(encoding="utf-8")
        alignment, _ = json.JSONDecoder().raw_decode(report.split("\n", 1)[1])
    workload_rows, pupil_rows, blink_rows, hrv_rows = [], [], [], []
    for condition, data in manifest.items():
        detail = run / data["detail_directory"]
        print(f"{condition}: extracting aligned workload and physiological windows", flush=True)
        model = _task_windows(detail, "mitls")
        human = _task_windows(detail, "hitls")
        workload_rows.extend(dict(condition=condition, **row) for row in _model_workload(model, data))
        for windows, recording in _eye_recordings(human, eye, quality):
            if not blink_only:
                pupil_rows.extend(dict(condition=condition, **row)
                                  for row in _human_pupil(windows, recording, quality))
            if include_blinks:
                blink_rows.extend(dict(condition=condition, **row) for row in _human_blinks(windows, recording))
        if include_hrv:
            hrv_rows.extend(dict(condition=condition, **row)
                            for row in _human_hrv(human, hrv, alignment["per_participant"]))
    workload = _with_tarc_allocations(pd.DataFrame(workload_rows), run, pairs)
    workload[TASK_KEYS] = workload[TASK_KEYS].fillna("")
    workload_tasks = _collapse(workload[workload["level"].eq("task")], TASK_KEYS,
                               "utilization_pct", order=True)
    output = run / "physiology_exploration"
    if pupil_quality_above is not None and quality != DEFAULT_PUPIL_QUALITY_ABOVE:
        output /= f"pupil_quality_gt_{quality}"
    data_dir = physiology_data(output)
    if not blink_only and pupil_rows:
        pupil = _with_tarc_allocations(pd.DataFrame(pupil_rows), run, pairs)
        pupil[TASK_KEYS] = pupil[TASK_KEYS].fillna("")
        pupil_comparison = _match_task_means(workload_tasks, _collapse(pupil, TASK_KEYS, "pupil_change_mm"))
        _write_comparison(pupil_comparison, "task_pupil_comparison.csv", data_dir, manifest)
    if blink_rows:
        blinks = pd.DataFrame(blink_rows)
        blinks[TASK_KEYS] = blinks[TASK_KEYS].fillna("")
        blinks.to_csv(data_dir / "task_blink_observations.csv", index=False)
        blink_comparison = _match_task_means(workload_tasks, _collapse_blinks(_with_tarc_allocations(blinks, run, pairs)))
        _write_comparison(blink_comparison, "task_blink_comparison.csv", data_dir, manifest)
    elif include_blinks:
        print("No task windows met the blink-signal coverage requirements.")
    if include_hrv and hrv_rows:
        procedure_keys = ["condition", "procedure"]
        hrv_comparison = _collapse(workload[workload["level"].eq("procedure")], procedure_keys,
                                  "utilization_pct").merge(
            _collapse(_with_tarc_allocations(pd.DataFrame(hrv_rows), run, pairs), procedure_keys, "rmssd_ms"),
            on=procedure_keys,
        )
        hrv_comparison = _write_comparison(hrv_comparison, "procedure_hrv_comparison.csv", data_dir, manifest)
        workload_bars(hrv_comparison, "rmssd_ms", "HITLS RMSSD (ms)", output / "procedure_workload_hrv.png",
                      "Heart-rate variability and model workload by procedure", groups=list(manifest),
                      subtitle="First eligible continuous 60-second window per procedure.")
    print(f"Output: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Existing validation run directory")
    measure = parser.add_mutually_exclusive_group()
    measure.add_argument("--pupil-quality-above", type=float, metavar="FRACTION",
                         help="Run pupil only at this threshold. The default full analysis uses > 0.50.")
    measure.add_argument("--blink-only", action="store_true", help="Generate the blink-rate comparison only")
    args = parser.parse_args()
    if args.pupil_quality_above is not None and not 0 <= args.pupil_quality_above < 1:
        parser.error("--pupil-quality-above must be in [0, 1)")
    run_exploration(args.run.resolve(), pupil_quality_above=args.pupil_quality_above, blink_only=args.blink_only)
