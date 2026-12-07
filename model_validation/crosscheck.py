"""Task-level crosscheck evidence for condition validation."""

from __future__ import annotations

import csv
import json
import re
from bisect import bisect_left, bisect_right
from collections import Counter
from pathlib import Path

import pandas as pd

from HITLS.performance.crosscheck_perf import (
    MIN_FIXATION_S, TASK_TABLE_PATH, _accepted_window_end, _find_best_rule,
    _manual_task_override, analyse_scenario, load_task_rules,
)
from MITLS.eye_movement.aoi_mapping import classify_fixation_to_aoi

_MOVE = re.compile(r"^\s*([\d.]+)\s+VISION\s+move-attention\b")
_DECISIONS = {
    "x-7-decide-crosscheck": True,
    "x-7-no-crosscheck": False,
}
SUMMARY_COLUMNS = ["source", "observation_id", "method", "n_assessable", "n_crosschecked", "rate_pct", "status"]
TASK_COLUMNS = [
    "source", "observation_id", "scenario", "condition", "procedure", "task_object",
    "task_value", "task_start_s", "task_end_natural_s", "task_end_accepted_s",
    "task_from_table", "crosscheck_aoi", "gaze_crosschecked", "max_target_dwell_s",
    "seen_aoi", "n_eye_samples_in_window", "decision_crosschecked",
    "decision_productions", "decision_times_s", "decision_status",
]


def recording_time_origin(path: Path) -> float:
    """Read the first usable timestamp in a model or pilot crosscheck recording."""
    with path.open(encoding="utf-8-sig", errors="replace") as stream:
        header = next(stream, "").split(";", 2)
        scale = 1e-6 if len(header) > 1 and header[1] == "relative_time_us" else 1.0
        for line in stream:
            fields = line.split(";", 6)
            if len(fields) == 7:
                try:
                    return float(fields[1]) * scale
                except ValueError:
                    continue
    raise ValueError(f"No recording timestamps in {path}")


def _model_events(run: Path) -> tuple[list[tuple[float, dict]], list[tuple[float, str, bool]], float]:
    states, decisions = [], []
    origin, end = None, 0.0
    path = run / "team-analyzer" / "cassandra_converted.csv"
    if not path.is_file():
        return states, decisions, end
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, delimiter=";")
        field = "timestamp" if "timestamp" in (reader.fieldnames or []) else "relative_time_us"
        scale = 1 if field == "timestamp" else 1_000_000
        for row in reader:
            try:
                stamp = float(row[field]) / scale
            except (KeyError, TypeError, ValueError):
                continue
            if origin is None:
                origin = stamp
            time = stamp - origin
            end = max(end, time)
            key = row.get("agent"), row.get("source")
            if key == ("TARS Agent", "current_state"):
                try:
                    state = json.loads(row["value"])
                except (TypeError, ValueError):
                    continue
                if isinstance(state, dict):
                    states.append((time, state))
            elif key == ("Cognitive_Model", "production_selected"):
                name = (row.get("value") or "").strip().casefold()
                decision = _DECISIONS.get(name.removeprefix("t-i-"))
                if decision is not None:
                    decisions.append((time, name, decision))
    return sorted(states, key=lambda event: event[0]), sorted(decisions), end


def _model_target_intervals(
    run: Path, *, target_labels: dict[tuple[int, int], str] | None = None,
) -> tuple[list[tuple[float, float, str]], tuple[float, float] | None]:
    """End each encoded target at the next attention shift or target encoding."""
    with (run / "trace_analyzer" / "trace.txt").open(encoding="utf-8", errors="replace") as stream:
        moves = sorted(float(match[1]) for line in stream if (match := _MOVE.match(line)))
    intervals, samples = [], {}
    with (run / "eye_movement" / "results_eye_movement.txt").open(encoding="utf-8") as stream:
        for line in stream:
            fields = line.rstrip().split("\t")
            try:
                time = float(fields[0])
                coordinates = int(fields[2]), int(fields[3])
            except (IndexError, ValueError):
                continue
            label = (target_labels or {}).get(coordinates) or classify_fixation_to_aoi(*coordinates)
            # Use the existing crosscheck categories on both sides. In the
            # model, an out-of-box target is the proxy for no_intersection.
            samples[time] = {
                "E_W_CAS": "PFD", "Central_Console": "pedestal", "Other": "no_intersection",
            }.get(label, label)
    ordered = sorted(samples.items())
    for index, (start, label) in enumerate(ordered):
        shift_index = bisect_right(moves, start)
        ends = []
        if index + 1 < len(ordered):
            ends.append(ordered[index + 1][0])
        if shift_index < len(moves):
            ends.append(moves[shift_index])
        if ends:
            intervals.append((start, min(ends), label))
    if not intervals:
        return intervals, None
    return intervals, (intervals[0][0], intervals[-1][1])


def _model_task_rows(run: Path, condition: str, rules: list, clock: dict, *, bounds=None) -> list[dict]:
    states, decisions, end = _model_events(run)
    decision_times = [event[0] for event in decisions]
    offset = clock.get("trace_offset_s")
    intervals, coverage = _model_target_intervals(run) if offset is not None else ([], None)
    starts = [interval[0] for interval in intervals]
    rows = []
    for index, (start, state) in enumerate(states):
        natural = states[index + 1][0] if index + 1 < len(states) else end
        if bounds is not None:
            if not bounds[0] <= start < bounds[1]:
                continue
            natural = min(natural, bounds[1])
        if natural <= start:
            continue
        accepted = _accepted_window_end(condition, start, natural)
        if bounds is not None:
            accepted = min(accepted, bounds[1])
        procedure, task, value = (str(state.get(k) or "") for k in ("procedure", "task_object", "value"))
        rule = _manual_task_override(procedure, task, value, rules) or _find_best_rule(f"{task} {value}", rules)
        targets = rule.crosscheck_aois if rule else ()
        choices = decisions[bisect_left(decision_times, start):bisect_left(decision_times, natural)]
        flags = {event[2] for event in choices}
        seen, hits, gaze, max_dwell = set(), 0, None, None
        if targets and coverage and offset is not None:
            left, right = start + offset, accepted + offset
            if left < coverage[1] and right > coverage[0]:
                max_dwell = 0.0
                for a, b, label in intervals[max(0, bisect_left(starts, left) - 1):bisect_left(starts, right)]:
                    overlap = min(b, right) - max(a, left)
                    if overlap <= 0:
                        continue
                    hits += 1
                    if label:
                        seen.add(label)
                    if label in targets:
                        max_dwell = max(max_dwell, overlap)
                # A positive hit is observable even in a partial window. A
                # miss requires the full window to be inside the gaze record.
                if max_dwell >= MIN_FIXATION_S - 1e-9:
                    gaze = True
                elif coverage[0] <= left and right <= coverage[1]:
                    gaze = False
        rows.append({
            "source": "MITLS", "observation_id": run.name, "scenario": run.name,
            "condition": condition, "procedure": procedure, "task_object": task, "task_value": value,
            "task_start_s": round(start, 6), "task_end_natural_s": round(natural, 6),
            "task_end_accepted_s": round(accepted, 6), "task_from_table": rule.task if rule else "",
            "crosscheck_aoi": "|".join(targets), "gaze_crosschecked": gaze,
            "max_target_dwell_s": round(max_dwell, 6) if max_dwell is not None else None,
            "seen_aoi": "|".join(sorted(seen)), "n_eye_samples_in_window": hits,
            "decision_crosschecked": next(iter(flags)) if len(flags) == 1 else None,
            "decision_productions": "|".join(event[1] for event in choices),
            "decision_times_s": "|".join(f"{event[0]:.6f}" for event in choices),
            "decision_status": "explicit" if len(flags) == 1 else ("conflicting" if flags else "no_explicit_decision"),
        })
    return rows


def _summary(source: str, observation: str, method: str, assessable: int, checked: int, status: str = "") -> dict:
    return {
        "source": source, "observation_id": observation, "method": method,
        "n_assessable": assessable, "n_crosschecked": checked,
        "rate_pct": 100 * checked / assessable if assessable else None,
        "status": status or ("assessed" if assessable else "no_assessable_tasks"),
    }


def build_crosscheck_tables(
    runs: list[Path], participants: list[dict], condition: str, hitls_root: Path,
    clocks: dict[str, dict], *, analyze_missing_hitls=False, model_bounds=None, hitls_bounds=None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep gaze and explicit decision denominators separate."""
    rules = load_task_rules(TASK_TABLE_PATH)
    tasks, summary = [], []
    for run in runs:
        clock = clocks.get(run.name, {})
        bounds = (model_bounds or {}).get(run.name)
        unavailable = run.name in (model_bounds or {}) and bounds is None
        rows = [] if unavailable else _model_task_rows(run, condition, rules, clock, bounds=bounds)
        tasks.extend(rows)
        for method, key in (("gaze", "gaze_crosschecked"), ("production_decision", "decision_crosschecked")):
            counts = Counter(row[key] for row in rows)
            status = "matched_task_unavailable" if unavailable else ""
            if not status and method == "gaze" and clock.get("trace_offset_s") is None:
                status = "gaze_clock_unaligned"
            summary.append(_summary("MITLS", run.name, method, counts[True] + counts[False], counts[True], status))
    for item in participants:
        pid = item["participant"]
        path = hitls_root / pid / "cleaned" / f"{pid}_crosscheck_perf_report.txt"
        try:
            report, _ = json.JSONDecoder().raw_decode(path.read_text(encoding="utf-8").lstrip())
        except (OSError, ValueError):
            if not analyze_missing_hitls:
                summary.append(_summary("HITLS", pid, "gaze", 0, 0, "report_unavailable"))
                continue
            report = {}
        assessable = checked = 0
        files = set(item["scenario_files"])
        scenarios = [scenario for scenario in report.get("scenarios", []) if scenario.get("file") in files]
        if analyze_missing_hitls:
            found = {scenario["file"] for scenario in scenarios}
            for filename in sorted(files - found):
                recording = hitls_root / pid / "scenarios" / filename
                if recording.is_file():
                    scenarios.append(analyse_scenario(str(recording), condition, rules))
        for scenario in scenarios:
            results = scenario.get("task_results", [])
            bounds = (hitls_bounds or {}).get((pid, scenario["file"]))
            if bounds is None:
                assessable += int(scenario.get("n_assessable", 0))
                checked += int(scenario.get("n_crosschecked", 0))
            else:
                origin = recording_time_origin(hitls_root / pid / "scenarios" / scenario["file"])
                start, end = (boundary - origin for boundary in bounds)
                # Saved task onsets are rounded to milliseconds.
                results = [task for task in results if start - 0.00051 <= task["task_start_s"] < end - 0.00051]
                assessable += sum(task.get("crosschecked") is not None for task in results)
                checked += sum(task.get("crosschecked") is True for task in results)
            for task in results:
                tasks.append({
                    **{key: task.get(key) for key in TASK_COLUMNS if key in task},
                    "source": "HITLS", "observation_id": pid, "scenario": scenario["file"],
                    "condition": condition, "gaze_crosschecked": task.get("crosschecked"),
                    "crosscheck_aoi": "|".join(task.get("crosscheck_aoi", [])),
                    "max_target_dwell_s": task.get("max_fix_dwell_s"),
                    "seen_aoi": "|".join(task.get("seen_aoi", [])),
                })
        summary.append(_summary("HITLS", pid, "gaze", assessable, checked,
                                "" if scenarios else "no_selected_scenario_in_report"))
    return pd.DataFrame(tasks, columns=TASK_COLUMNS), pd.DataFrame(summary, columns=SUMMARY_COLUMNS)
