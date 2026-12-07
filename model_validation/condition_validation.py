"""Single-condition MITLS vs HITLS model validation.

This is the condition-selectable counterpart to the legacy three-condition
validation suite. It consumes a same-condition MITLS aggregate and compares its
source repetitions with either every participant in a HITLS condition or a
runway-specific subset such as ``TARP-F-24R``. Timing and eye-tracking AOI
proportions share one aligned scenario → procedure → task hierarchy.
"""

from __future__ import annotations

import csv
import json
import os
import re
import tempfile
from dataclasses import asdict
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path

_matplotlib_cache = Path(tempfile.gettempdir()) / "mitls-model-validation-matplotlib"
_matplotlib_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_matplotlib_cache))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.special import rel_entr
from scipy.stats import mannwhitneyu

from model_validation.outliers import (
    METHOD, OUTLIER_COLOR, OUTLIER_LABEL, OUTLIER_POINT, RULE_DESCRIPTION,
    excluded_counts_label, exclusion_label, outlier_mask,
)
from model_validation.shared.gaze_clock import GazeClock, align_mitls_gaze_clock
from model_validation.shared.gaze_time import (
    GazeInterval, MAX_FRAME_GAP_S, UNTRACKED, gaze_intervals, gaze_seconds,
)


# HITLS eye-tracking settings (milliseconds)
HITLS_AOI_BRIDGE_LIMIT_MS = 2000  # Fill a miss only when matching hits are closer than this.
MIN_AOI_TASK_MEDIAN_S = 1.0     # Set to 0 to show every task in AoI figures.
AOI_TASK_KEYS = ["procedure", "task_object", "task_value"]

# Verified experimental recordings also listed in the cleaned crosscheck reports.
HITLS_SCENARIO_OVERRIDES = {
    ("TARP-F", "P08"): "scenario_02_TARP-F_24L_alt_ingescape.csv",
    ("TARP-S", "P08"): "scenario_01_TARP-S_06R_winds_ingescape.csv",
    ("TARP-F", "P20"): "scenario_07_TARP-F_alt_24L_ingescape.csv",
    ("TARP-S", "P20"): "scenario_10_TARP-S_winds_06R_ingescape.csv",
}

# Legacy reports can point to filenames used before training exports were
# renamed. Use the verified experimental recording when that report path is absent.
HITLS_RECORDING_CORRECTIONS = {
    ("P20", "scenario_01_TARS_ingescape.csv"): "scenario_15_TARS_flaps_24LR_ingescape.csv",
}


ROOT = Path(__file__).resolve().parents[1]
MITLS_OUTPUT = ROOT / "MITLS" / "output"
AGGREGATES = MITLS_OUTPUT / "aggregates"
HITLS = ROOT / "HITLS"
VALIDATION_RUNS = ROOT / "model_validation" / "runs"

PROCEDURE_ORDER = [
    "BEFORE TAKEOFF",
    "LINE-UP AND HOLD",
    "TAKEOFF",
    "ENG FAILURE DURING TAKEOFF",
    "ENGINE FIRE",
    "DECLARE PANPAN",
    "AFTER TAKEOFF",
]

TIMING_START_PROCEDURE = "BEFORE TAKEOFF"
TIMING_START_TASK = "Takeoff clearance"
TIMING_END_PROCEDURE = "AFTER TAKEOFF"
TIMING_END_TASK = "LANDING GEAR Handle"
TIMING_END_VALUE = "UP"
TIMING_OTHER_PROCEDURE = "Other / unclassified procedures"
# Set to False to restore ENGINE FIRE / Checklist / ORDER START in all timing summaries.
EXCLUDE_ENGINE_FIRE_CHECKLIST_GATE_FROM_TIMING = False

# TARS timing-only recoveries. Keep full-session sources bounded to the
# verified trial so that a different trial's clearance or endpoint cannot match.
TARS_CHECKLIST_TIMING_ENDPOINTS = {
    ("P03", "scenario_22_TARS_24R_ingescape.csv"),
    ("P04", "scenario_02_TARS_24R_ingescape.csv"),
    ("P06", "scenario_12_TARS_24L_alt_ingescape.csv"),
    ("P11", "scenario_17_TARS_06R_flaps_ingescape.csv"),
    ("P13", "scenario_16_TARS_24L_winds_ingescape.csv"),
}
P02_TARS_TIMING_BOUNDS = (1776123659.292, 1776123963.639)
P15_TARS_BACKUP_WINDOW = ("24/05/2026", "14:49:46", "14:55:35")

AOI_MAP = {
    "TARS": ["TARS"],
    "PFD": ["PFD"],
    "ND": ["ND", "E_W_CAS"],
    "pedestal": ["Central_Console"],
    "Outside_Window": ["Outside_Window"],
    "no_intersection": ["Other"],
}

AOI_ORDER = list(AOI_MAP)
GAZE_AOI_ORDER = [*AOI_ORDER, UNTRACKED]
MITLS_AOI_TO_CANONICAL = {
    model_name: human_name
    for human_name, model_names in AOI_MAP.items()
    for model_name in model_names
}
HITLS_AOI_MAP = {
    "TARS": "TARS",
    "PFD": "PFD",
    "ND": "ND",
    "pedestal": "pedestal",
    "center_OTW": "Outside_Window",
    "left_OTW": "Outside_Window",
    "leftmost_OTW": "Outside_Window",
    "right_OTW": "Outside_Window",
    "rightmost_OTW": "Outside_Window",
}


def _read_first_json(path: Path) -> dict:
    content = path.read_text(encoding="utf-8").lstrip()
    data, _ = json.JSONDecoder().raw_decode(content)
    return data


def _latest_aggregate(condition_dir: Path) -> Path | None:
    candidates = sorted(
        (path for path in condition_dir.glob("aggregate_*") if path.is_dir()),
        reverse=True,
    )
    return candidates[0] if candidates else None


def discover_mitls_conditions() -> list[str]:
    """Return aggregate condition names that have a readable manifest."""
    if not AGGREGATES.exists():
        return []
    found = []
    for condition_dir in sorted(path for path in AGGREGATES.iterdir() if path.is_dir()):
        aggregate = _latest_aggregate(condition_dir)
        if aggregate and (aggregate / "aggregate_manifest.json").is_file():
            found.append(condition_dir.name)
    return found


def discover_latest_mitls_run() -> Path | None:
    """Find the newest completed validation input directly under MITLS/output."""
    candidates = []
    for path in MITLS_OUTPUT.glob("run_*_results_*"):
        match = re.fullmatch(
            r"run_.+_results_(\d+)_(\d{4}(?:_\d{2}){5})", path.name,
        )
        if match and path.is_dir():
            candidates.append((match[2], int(match[1]), path))

    for _, _, run in sorted(candidates, reverse=True):
        try:
            metadata = _read_first_json(run / "run_metadata.json")
            if not isinstance(metadata, dict) or not str(metadata.get("condition_name") or "").strip():
                continue
            required = (
                run / "team-analyzer" / "cassandra_converted.csv",
                run / "eye_movement" / "results_eye_movement.txt",
            )
            if all(path.is_file() and path.stat().st_size for path in required):
                return run
        except (OSError, ValueError):
            continue
    return None


def _split_hitls_scope(scope: str) -> tuple[str, str | None]:
    match = re.fullmatch(r"(.+)-(\d{2}[LR])", scope)
    return (match.group(1), match.group(2)) if match else (scope, None)


def discover_hitls_conditions() -> list[str]:
    """Discover base conditions and runway-specific participant subsets."""
    bases: set[str] = set()
    scoped: set[str] = set()
    pattern = re.compile(r"_(TARS|TARC|TARP-S|TARP-F)_(\d{2}[LR])(?:_|\.)")
    for report in HITLS.glob("P*/cleaned/P*_time_perf_report.txt"):
        try:
            conditions = _read_first_json(report).get("conditions", {})
        except (OSError, json.JSONDecodeError):
            continue
        for condition, payload in conditions.items():
            bases.add(condition)
            for filename in payload.get("scenario_files", []):
                match = pattern.search(filename)
                if match and match.group(1) == condition:
                    scoped.add(f"{condition}-{match.group(2)}")
    preferred = ["TARS", "TARC", "TARP-S", "TARP-F"]
    base_order = [value for value in preferred if value in bases]
    base_order.extend(sorted(bases - set(base_order)))
    return base_order + sorted(scoped)


def resolve_mitls_condition(requested: str) -> str:
    """Resolve exact names and unambiguous prefixes such as TARP-F-24-R."""
    available = discover_mitls_conditions()
    if requested in available:
        return requested
    normalized = requested.rstrip("-")
    matches = [name for name in available if name.startswith(normalized)]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise ValueError(
            f"Unknown MITLS condition {requested!r}. Available: {', '.join(available)}"
        )
    raise ValueError(
        f"MITLS condition {requested!r} is ambiguous: {', '.join(matches)}"
    )


def _load_model_runs(
    condition: str, n_reps: int | None, *, latest_repetitions: bool = False,
) -> tuple[Path, dict, list[Path]]:
    aggregate = _latest_aggregate(AGGREGATES / condition)
    if aggregate is None:
        raise FileNotFoundError(f"No aggregate found for MITLS condition {condition}")
    manifest = json.loads((aggregate / "aggregate_manifest.json").read_text(encoding="utf-8"))
    archive = MITLS_OUTPUT / "old_output"
    run_roots = (MITLS_OUTPUT, archive, *sorted(archive.glob("????_??_??")))
    runs = []
    for name in manifest.get("source_runs", []):
        for root in run_roots:
            run = root / name
            if run.is_dir():
                runs.append(run)
                break
    if n_reps is not None:
        if latest_repetitions:
            # The suffix is the run timestamp. Repetition numbers reset between batches.
            runs = sorted(set(runs), key=lambda path: (path.name[-19:], path.name))[-n_reps:]
            if len(runs) < n_reps:
                raise ValueError(f"{condition} has {len(runs)} available runs; {n_reps} required")
        else:
            runs = runs[:n_reps]
    if not runs:
        raise ValueError(
            f"Aggregate {aggregate.name} has no available source runs in "
            f"{MITLS_OUTPUT} or its old_output archive"
        )
    return aggregate, manifest, runs


def _load_hitls_participants(scope: str) -> list[dict]:
    base, runway = _split_hitls_scope(scope)
    selected = {}
    for report in sorted(HITLS.glob("P*/cleaned/P*_time_perf_report.txt")):
        try:
            data = _read_first_json(report)
        except (OSError, json.JSONDecodeError):
            continue
        payload = data.get("conditions", {}).get(base)
        if not payload:
            continue
        pid = data.get("participant", report.parents[1].name)
        selected[pid] = {
            "participant": pid,
            "payload": payload,
            "scenario_files": list(dict.fromkeys(
                _hitls_recording_path(HITLS, pid, name).name for name in payload.get("scenario_files", [])
            )),
            "report": report,
        }
    for (condition, pid), filename in HITLS_SCENARIO_OVERRIDES.items():
        if condition != base or not (HITLS / pid / "scenarios" / filename).is_file():
            continue
        item = selected.setdefault(pid, {"participant": pid})
        item["scenario_files"] = [filename]
    if scope == "TARS" and (HITLS / "P15" / "P15_ingescape_backup_1.log").is_file():
        selected.setdefault("P15", {"participant": "P15", "scenario_files": []})
    participants = []
    for _, item in sorted(selected.items()):
        if runway:
            item["scenario_files"] = [
                name for name in item["scenario_files"] if re.search(rf"_{runway}(?:_|\.)", name)
            ]
            if not item["scenario_files"]:
                continue
        participants.append(item)
    if not participants:
        raise ValueError(f"No HITLS participants matched {scope}")
    return participants


def _hitls_recording_path(root: Path, participant: str, filename: str) -> Path:
    path = root / participant / "scenarios" / filename
    correction = HITLS_RECORDING_CORRECTIONS.get((participant, filename))
    if correction and not path.is_file():
        replacement = path.with_name(correction)
        if replacement.is_file():
            return replacement
    return path


def _describe(values: list[float]) -> dict:
    clean = np.asarray([value for value in values if np.isfinite(value)], dtype=float)
    return {
        "n": int(clean.size),
        "mean": float(clean.mean()) if clean.size else float("nan"),
        "sd": float(clean.std(ddof=1)) if clean.size > 1 else 0.0,
    }


def _comparison_row(domain: str, metric: str, model: list[float], human: list[float]) -> dict:
    model_stats = _describe(model)
    human_stats = _describe(human)
    nmae = (
        (model_stats["mean"] - human_stats["mean"]) / human_stats["mean"]
        if human_stats["mean"] not in (0, float("nan")) and np.isfinite(human_stats["mean"])
        else float("nan")
    )
    p_value = float("nan")
    if model_stats["n"] and human_stats["n"]:
        p_value = float(mannwhitneyu(model, human, alternative="two-sided").pvalue)
    return {
        "domain": domain,
        "metric": metric,
        "model_n": model_stats["n"],
        "model_mean": model_stats["mean"],
        "model_sd": model_stats["sd"],
        "hitls_n": human_stats["n"],
        "hitls_mean": human_stats["mean"],
        "hitls_sd": human_stats["sd"],
        "nmae": nmae,
        "mann_whitney_p": p_value,
    }


def _current_state_events(
    path: Path, *, bounds: tuple[float, float] | None = None, include_allocation_delays: bool = False,
) -> list[dict]:
    """Load ordered TARS current-state onsets from an Ingescape CSV."""
    events = []
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream, delimiter=";")
        fields = set(reader.fieldnames or [])
        if "timestamp" in fields:
            time_field = "timestamp"
            time_scale = 1.0
        elif "relative_time_us" in fields:
            time_field = "relative_time_us"
            time_scale = 1_000_000.0
        else:
            return events
        for row in reader:
            if row.get("agent") != "TARS Agent" or row.get("source") != "current_state":
                continue
            try:
                timestamp = float(row[time_field]) / time_scale
                if bounds is not None and not bounds[0] <= timestamp <= bounds[1]:
                    continue
                payload = json.loads(row["value"])
            except (ValueError, json.JSONDecodeError, TypeError):
                continue
            events.append({
                "timestamp": timestamp,
                "procedure": str(payload.get("procedure", "")),
                "task_object": str(payload.get("task_object", "")),
                "value": str(payload.get("value", "")),
                "human_role": str(payload.get("human_role", "")),
                "autonomy_role": str(payload.get("autonomy_role", "")),
                "interaction": str(payload.get("interaction", "")),
            })
            if include_allocation_delays:
                events[-1].update({key: payload.get(key) for key in ("delay_before_action", "delay_after_action")})
    return sorted(events, key=lambda event: event["timestamp"])


def _is_timing_endpoint(event: dict) -> bool:
    return (
        event["procedure"] == TIMING_END_PROCEDURE
        and event["task_object"] == TIMING_END_TASK
        and event["value"] == TIMING_END_VALUE
    )


def _backup_timing_events(path: Path, date: str, start: str, end: str) -> list[dict]:
    """Read current-state onsets from the verified P15 backup trial."""
    events = []
    marker = ".current_state to string "
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if marker not in line:
                continue
            fields = line.split(";", 5)
            if len(fields) != 6 or fields[4] != "model_write":
                continue
            day, clock = fields[1:3]
            if day != date or not start <= clock[:8] <= end:
                continue
            try:
                payload, _ = json.JSONDecoder().raw_decode(line.split(marker, 1)[1])
                timestamp = datetime.strptime(clock, "%H:%M:%S.%f")
            except ValueError:
                continue
            midnight = timestamp.replace(hour=0, minute=0, second=0, microsecond=0)
            events.append({
                "timestamp": (timestamp - midnight).total_seconds(),
                "procedure": payload.get("procedure", ""),
                "task_object": payload.get("task_object", ""),
                "value": payload.get("value", ""),
            })
    return sorted(events, key=lambda event: event["timestamp"])


def _aligned_events(path: Path, *, allow_partial: bool = False) -> list[dict] | None:
    """Return aligned events, optionally keeping the recorded prefix."""
    return _align_timing_events(_current_state_events(path), allow_partial=allow_partial)


def _align_timing_events(
    events: list[dict], *, allow_partial: bool = False, allow_checklist_end: bool = False,
) -> list[dict] | None:
    end = next((event for event in events if _is_timing_endpoint(event)), None)
    if end is None and allow_checklist_end:
        end = next((
            event for event in events
            if (event["procedure"], event["task_object"], event["value"])
            == (TIMING_END_PROCEDURE, "Checklist", "ORDER START")
        ), None)
    if end is None:
        if not allow_partial or not events:
            return None
        end = events[-1]
        task_fields = ("procedure", "task_object", "value")
        final_key = tuple(" ".join(end[field].casefold().split()) for field in task_fields)
        for event in reversed(events[:-1]):
            if tuple(" ".join(event[field].casefold().split()) for field in task_fields) != final_key:
                break
            end = event

    # A recording may contain an aborted BEFORE TAKEOFF fragment, a briefing,
    # and then the actual scenario restart. Use the last explicit clearance
    # before the endpoint so those warm-up events do not inflate either timing
    # or gaze windows.
    explicit_starts = [
        event for event in events
        if event["timestamp"] <= end["timestamp"]
        and event["procedure"] == TIMING_START_PROCEDURE
        and event["task_object"] == TIMING_START_TASK
    ]
    start = explicit_starts[-1] if explicit_starts else None
    if start is None:
        # Late recordings can begin after Takeoff clearance. In that case use
        # the first event of the last contiguous BEFORE TAKEOFF block.
        block_starts = []
        previous_procedure = None
        for event in events:
            if event["timestamp"] > end["timestamp"]:
                break
            if (
                event["procedure"] == TIMING_START_PROCEDURE
                and previous_procedure != TIMING_START_PROCEDURE
            ):
                block_starts.append(event)
            previous_procedure = event["procedure"]
        start = block_starts[-1] if block_starts else None
    if start is None or end["timestamp"] < start["timestamp"]:
        return None
    return [
        event for event in events
        if start["timestamp"] <= event["timestamp"] <= end["timestamp"]
    ]


def _stream_timing(path: Path) -> dict | None:
    """Measure the aligned scenario interval and every included procedure.

    The interval starts at Takeoff clearance (or the first BEFORE TAKEOFF task
    when a participant recording begins late) and stops at the onset of AFTER
    TAKEOFF / LANDING GEAR Handle / UP. Each interval between consecutive
    task onsets is assigned once to the procedure at its start.
    """
    return _sum_timing_intervals(_aligned_events(path))


def _sum_timing_intervals(included: list[dict] | None) -> dict | None:
    if not included:
        return None
    start = included[0]
    end = included[-1]
    result = {
        "aligned_scenario": 0.0,
        "raw_aligned_scenario_s": end["timestamp"] - start["timestamp"],
        "engine_fire_gate_excluded_s": 0.0,
        **dict.fromkeys((*PROCEDURE_ORDER, TIMING_OTHER_PROCEDURE), 0.0),
    }
    for current, duration, excluded in _timing_intervals(included):
        if excluded:
            result["engine_fire_gate_excluded_s"] += duration
            continue
        procedure = current["procedure"].strip()
        if procedure not in PROCEDURE_ORDER:
            procedure = TIMING_OTHER_PROCEDURE
        result[procedure] += duration
        result["aligned_scenario"] += duration
    return result


def _te_production_rate(path: Path, events: list[dict] | None) -> float:
    """Count selected t-e productions per minute inside the aligned scenario."""
    if not events:
        return np.nan
    start, end = events[0]["timestamp"], events[-1]["timestamp"]
    if end <= start:
        return np.nan
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, delimiter=";")
        fields = set(reader.fieldnames or [])
        if not {"agent", "source", "value"} <= fields:
            return np.nan
        field = "timestamp" if "timestamp" in fields else "relative_time_us"
        if field not in fields:
            return np.nan
        scale = 1 if field == "timestamp" else 1_000_000
        count = 0
        for row in reader:
            if row["agent"] != "Cognitive_Model" or row["source"] != "production_selected":
                continue
            if not (row["value"] or "").strip().casefold().startswith("t-e-"):
                continue
            try:
                timestamp = float(row[field]) / scale
            except (ValueError, TypeError):
                continue
            count += start <= timestamp < end
    return 60 * count / (end - start)


def _timing_intervals(events: list[dict]) -> Iterable[tuple[dict, float, bool]]:
    """Classify intervals after pairing original onsets so neighbors retain their durations."""
    for current, following in zip(events, events[1:]):
        excluded = EXCLUDE_ENGINE_FIRE_CHECKLIST_GATE_FROM_TIMING and (
            current["procedure"].strip().casefold(),
            current["task_object"].strip().casefold(),
            current["value"].strip().casefold(),
        ) == ("engine fire", "checklist", "order start")
        yield current, following["timestamp"] - current["timestamp"], excluded


def _stream_task_durations(
    path: Path, *, allow_partial: bool = False, aligned_events: list[dict] | None = None,
) -> list[dict]:
    """Return task onset-to-next-onset durations inside the aligned window."""
    included = _aligned_events(path, allow_partial=allow_partial) if aligned_events is None else aligned_events
    if not included or len(included) < 2:
        return []
    rows = []
    # The final recorded event has no following onset in the aligned interval.
    for current, duration, excluded in _timing_intervals(included):
        if excluded:
            continue
        rows.append({
            "procedure": current["procedure"],
            "task_object": current["task_object"],
            "task_value": current["value"],
            "duration_s": duration,
        })
    return rows


def _aoi_windows(
    path: Path, *, clock: GazeClock | None = None, allow_partial: bool = False,
    use_scenario_bounds: bool = False,
    aligned_events: list[dict] | None = None,
) -> list[dict]:
    """Build aligned scenario, procedure, and task gaze windows.

    Task windows use the same onset-to-next-onset definition as task timing.
    The scenario ends immediately before the LANDING GEAR Handle/UP boundary
    event; procedure windows are the union of their included task windows.
    Partial recordings use the last observed task onset as the upper bound.
    """
    events = _aligned_events(path, allow_partial=allow_partial) if aligned_events is None else aligned_events
    if not events or len(events) < 2:
        return []
    origin, offset = 0.0, 0.0
    if clock is not None:
        if clock.cassandra_origin_s is None or clock.trace_offset_s is None:
            return []
        origin, offset = clock.cassandra_origin_s, clock.trace_offset_s

    intervals = []
    for index, (current, following) in enumerate(zip(events, events[1:])):
        start = current["timestamp"] - origin + offset
        end = following["timestamp"] - origin + offset
        if end <= start or current["procedure"] not in PROCEDURE_ORDER:
            continue
        intervals.append({
            "procedure": current["procedure"].strip(),
            "task_object": current["task_object"].strip(),
            "task_value": current["value"].strip(),
            "task_order": index,
            "start_s": start,
            "end_s": end,
        })
    if not intervals:
        return []

    windows = [{
        "level": "scenario",
        "procedure": "",
        "task_object": "",
        "task_value": "",
        "task_order": -1,
        "start_s": events[0]["timestamp"] - origin + offset if use_scenario_bounds else intervals[0]["start_s"],
        "end_s": events[-1]["timestamp"] - origin + offset if use_scenario_bounds else intervals[-1]["end_s"],
        "recording_coverage": "complete" if _is_timing_endpoint(events[-1]) else "partial",
        "endpoint_procedure": events[-1]["procedure"],
    }]
    for procedure in PROCEDURE_ORDER:
        selected = [row for row in intervals if row["procedure"] == procedure]
        if selected:
            windows.append({
                "level": "procedure",
                "procedure": procedure,
                "task_object": "",
                "task_value": "",
                "task_order": min(row["task_order"] for row in selected),
                "start_s": min(row["start_s"] for row in selected),
                "end_s": max(row["end_s"] for row in selected),
            })
    windows.extend({"level": "task", **row} for row in intervals)
    return windows


def _mitls_gaze_intervals(run: Path) -> list[GazeInterval]:
    """Use visual target changes as a proxy for gaze between ACT-R events."""
    from model_validation.shared.mitls_loader import _assign_aoi

    path = run / "eye_movement" / "results_eye_movement.txt"
    if not path.is_file():
        return []
    samples = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            fields = line.rstrip("\r\n").split("\t")
            try:
                timestamp = float(fields[0])
            except ValueError:
                continue
            try:
                label = MITLS_AOI_TO_CANONICAL[_assign_aoi(int(fields[2]), int(fields[3]))]
            except (IndexError, ValueError):
                label = None
            samples.append((timestamp, label))
    return gaze_intervals(samples, sampled=False)


def _hitls_gaze_samples(path: Path) -> list[tuple[float, str | None]]:
    """Extract HITLS gaze samples, retaining unmapped hits as gap boundaries."""
    samples = []
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream, delimiter=";")
        fields = set(reader.fieldnames or [])
        if "timestamp" in fields:
            time_field, time_scale = "timestamp", 1.0
        elif "relative_time_us" in fields:
            time_field, time_scale = "relative_time_us", 1_000_000.0
        else:
            return []
        current_count = "0"
        for row in reader:
            if row.get("agent") != "SmartEyeProBridge":
                continue
            source = row.get("source")
            if source == "filtered_closest_world_count":
                current_count = row.get("value", "0")
                if current_count == "0":
                    label = "no_intersection"
                else:
                    continue
            elif source == "filtered_closest_world_object_name" and current_count == "1":
                label = HITLS_AOI_MAP.get(row.get("value", ""))
            else:
                continue
            try:
                timestamp = float(row[time_field]) / time_scale
            except (KeyError, TypeError, ValueError):
                continue
            samples.append((timestamp, label))
    return samples


def _bridge_hitls_aoi_gaps(
    samples: list[tuple[float, str | None]],
) -> tuple[list[tuple[float, str | None]], int]:
    """Relabel observed misses bracketed by the same AoI within the bridge limit."""
    filtered = []
    pending_misses = []
    previous_hit = None
    relabelled = 0
    for timestamp, label in samples:
        if label == "no_intersection":
            pending_misses.append(timestamp)
            continue

        # Compare at microsecond precision so epoch floats cannot turn an
        # threshold-length interval into a value just below the strict limit.
        if pending_misses and label is not None and previous_hit is not None:
            previous_time, previous_label = previous_hit
            elapsed_us = round((timestamp - previous_time) * 1_000_000)
            if previous_label == label and 0 <= elapsed_us < HITLS_AOI_BRIDGE_LIMIT_MS * 1000:
                filtered.extend((miss_time, label) for miss_time in pending_misses)
                relabelled += len(pending_misses)
                pending_misses.clear()

        filtered.extend((miss_time, "no_intersection") for miss_time in pending_misses)
        pending_misses.clear()
        # An actual hit on a world object outside our AoI map breaks the chain.
        previous_hit = None if label is None else (timestamp, label)
        filtered.append((timestamp, label))

    filtered.extend((miss_time, "no_intersection") for miss_time in pending_misses)
    return filtered, relabelled


def _aoi_observation_rows(
    source: str,
    observation_id: str,
    windows: list[dict],
    *,
    intervals: list[GazeInterval],
    participant: str = "",
    recording_coverage: str = "complete",
    raw_intervals: list[GazeInterval] | None = None,
) -> list[dict]:
    """Calculate gaze-time shares per window."""
    rows = []
    if not intervals:
        return rows
    for window in windows:
        start, end = window["start_s"], window["end_s"]
        seconds = gaze_seconds(intervals, start, end)
        raw_seconds = gaze_seconds(raw_intervals, start, end) if raw_intervals is not None else None
        for aoi in GAZE_AOI_ORDER:
            dwell = seconds.get(aoi, 0.0)
            metrics = {
                "gaze_time_s": dwell,
                "window_duration_s": end - start,
                "gaze_time_percentage": 100.0 * dwell / (end - start),
            }
            if raw_seconds is not None:
                raw = raw_seconds.get(aoi, 0.0)
                metrics.update(raw_gaze_time_s=raw, raw_gaze_time_percentage=100.0 * raw / (end - start))
            rows.append({
                "source": source,
                "observation_id": observation_id,
                "participant": participant,
                "recording_coverage": recording_coverage,
                "level": window["level"],
                "procedure": window["procedure"],
                "task_object": window["task_object"],
                "task_value": window["task_value"],
                "task_order": window["task_order"],
                "aoi": aoi,
                **metrics,
                "window_start_s": start,
                "window_end_s": end,
            })
    return rows


def _hitls_scenarios(
    participants: list[dict], scope: str | None,
) -> list[tuple[str, str]]:
    """Select the shared participant inventory's recordings in scope."""
    _, runway = _split_hitls_scope(scope or "")
    filenames = {item["participant"]: item["scenario_files"] for item in participants}
    return [
        (pid, filename)
        for pid, names in sorted(filenames.items())
        for filename in dict.fromkeys(names)
        if runway is None or re.search(rf"_{runway}(?:_|\.)", filename)
    ]


def _aoi_hierarchy_frames(
    runs: list[Path], participants: list[dict], *, hitls_scope: str | None = None,
    hitls_eye_participant: str | None = None,
    excluded_eye_participants: frozenset[str] = frozenset(),
    hitls_relabelled_by_scenario: dict[str, int] | None = None,
    hitls_coverage: dict[str, str] | None = None,
    mitls_gaze_alignment: dict[str, dict] | None = None,
    exclude_outliers: bool = True,
    gear_endpoint_scenarios: set[tuple[str, str]] | None = None,
    model_alignment_overrides: dict[str, list[dict]] | None = None,
    matched_hitls_scenarios: set[tuple[str, str]] = frozenset(),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return gaze-time observations and comparisons."""
    model_rows = []
    for run in runs:
        event_path = run / "team-analyzer" / "cassandra_converted.csv"
        clock = align_mitls_gaze_clock(run)
        if mitls_gaze_alignment is not None:
            mitls_gaze_alignment[run.name] = asdict(clock)
        if clock.status != "aligned":
            print(f"Skipping MITLS gaze for {run.name}: {clock.detail}")
            continue
        override = (model_alignment_overrides or {}).get(run.name)
        windows = _aoi_windows(event_path, clock=clock, aligned_events=override,
                               use_scenario_bounds=override is not None)
        model_rows.extend(_aoi_observation_rows(
            "MITLS", run.name, windows, intervals=_mitls_gaze_intervals(run),
            recording_coverage=windows[0]["recording_coverage"] if windows else "unaligned",
        ))

    human_rows = []
    observed_end = gear_endpoint_scenarios is not None
    allow_partial = observed_end or _split_hitls_scope(hitls_scope or "")[0] == "TARP-F"
    for pid, scenario_file in _hitls_scenarios(participants, hitls_scope):
        if hitls_eye_participant is not None and pid != hitls_eye_participant:
            continue
        observation_id = f"{pid}/{scenario_file}"
        if pid in excluded_eye_participants:
            if hitls_coverage is not None:
                hitls_coverage[observation_id] = "excluded_by_request"
            continue
        path = HITLS / pid / "scenarios" / scenario_file
        if not path.is_file():
            if hitls_coverage is not None:
                hitls_coverage[observation_id] = "missing_recording"
            continue
        windows = _aoi_windows(path, allow_partial=allow_partial, use_scenario_bounds=observed_end)
        if not windows:
            if hitls_coverage is not None:
                hitls_coverage[observation_id] = "unalignable"
            continue
        scenario = windows[0]
        if observed_end and (pid, scenario_file) not in matched_hitls_scenarios:
            if scenario["recording_coverage"] == "partial":
                endpoint_procedure = scenario["endpoint_procedure"]
                windows = [window for window in windows
                           if window["level"] != "procedure" or window["procedure"] != endpoint_procedure]
            elif (pid, scenario_file) not in gear_endpoint_scenarios:
                windows = [scenario]
        raw = [
            (timestamp, label) for timestamp, label in _hitls_gaze_samples(path)
            if scenario["start_s"] <= timestamp < scenario["end_s"]
        ]
        gaze, relabelled = _bridge_hitls_aoi_gaps(raw)
        intervals = gaze_intervals(gaze, sampled=True)
        if hitls_coverage is not None:
            hitls_coverage[observation_id] = scenario["recording_coverage"] if intervals else "no_gaze"
        if not intervals:
            continue
        if hitls_relabelled_by_scenario is not None:
            hitls_relabelled_by_scenario[observation_id] = relabelled
        human_rows.extend(_aoi_observation_rows(
            "HITLS", observation_id, windows, participant=pid,
            recording_coverage=scenario["recording_coverage"],
            intervals=intervals, raw_intervals=gaze_intervals(raw, sampled=True),
        ))
    model_frame, human_frame = pd.DataFrame(model_rows), pd.DataFrame(human_rows)
    for frame in (model_frame, human_frame):
        if frame.empty:
            for column in ("level", "procedure", "task_object", "task_value", "aoi", "excluded_outlier"):
                frame[column] = pd.Series(dtype=bool if column == "excluded_outlier" else str)
    comparisons = _compare_aoi_hierarchy(model_frame, human_frame, exclude_outliers=exclude_outliers)
    return model_frame, human_frame, comparisons


def _compare_aoi_hierarchy(
    model_frame: pd.DataFrame, human_frame: pd.DataFrame, *,
    exclude_outliers: bool = True,
) -> pd.DataFrame:
    columns = [
        "level", "procedure", "task_object", "task_value", "aoi"
    ]
    frames = {"model": model_frame, "human": human_frame}
    grouped: dict[str, dict[tuple[str, ...], list[tuple[int, float, bool]]]] = {
        side: {} for side in frames
    }
    labels: dict[tuple[str, ...], dict] = {}
    encountered: list[tuple[str, ...]] = []

    def collect(side: str, frame: pd.DataFrame) -> None:
        if frame.empty:
            return
        for index, row in frame.iterrows():
            key = (
                row["level"],
                row["procedure"].strip().upper(),
                row["task_object"].strip().casefold(),
                row["task_value"].strip().casefold(),
                row["aoi"],
            )
            if key not in labels:
                labels[key] = {name: row[name] for name in columns}
                labels[key]["task_order"] = int(row["task_order"])
                encountered.append(key)
            grouped[side].setdefault(key, []).append((
                index, float(row["gaze_time_percentage"]), row["recording_coverage"] == "partial",
            ))

    for side, frame in frames.items():
        frame["excluded_outlier"] = False
        collect(side, frame)
    level_rank = {"scenario": 0, "procedure": 1, "task": 2}
    procedure_rank = {name: index for index, name in enumerate(PROCEDURE_ORDER)}
    aoi_rank = {name: index for index, name in enumerate(GAZE_AOI_ORDER)}
    encounter_rank = {key: index for index, key in enumerate(encountered)}
    ordered = sorted(labels, key=lambda key: (
        level_rank.get(labels[key]["level"], 9),
        procedure_rank.get(labels[key]["procedure"], 9),
        labels[key]["task_order"],
        aoi_rank.get(labels[key]["aoi"], 9),
        encounter_rank[key],
    ))
    comparison_rows = []
    for key in ordered:
        label = labels[key]
        retained, excluded_counts = {}, {}
        hitls_n_partial = 0
        for side, frame in frames.items():
            observations = grouped[side].get(key, [])
            values = [value for _, value, _ in observations]
            flags = outlier_mask(values, exclude_outliers)
            excluded = [index for (index, _, _), flag in zip(observations, flags) if flag]
            if excluded:
                frame.loc[excluded, "excluded_outlier"] = True
            excluded_counts[f"{'hitls' if side == 'human' else 'model'}_outliers_excluded"] = len(excluded)
            retained[side] = [value for value, flag in zip(values, flags) if not flag]
            if side == "human":
                hitls_n_partial = sum(partial and not flag for (_, _, partial), flag in zip(observations, flags))
        comparison = _comparison_row(
            f"aoi_{label['level']}",
            f"{label['aoi']} gaze time share (%)",
            retained["model"], retained["human"],
        )
        comparison_rows.append({
            **label, **comparison, "hitls_n_partial": hitls_n_partial,
            **excluded_counts,
        })
    fields = [*columns, "task_order", *_comparison_row("", "", [], []), "hitls_n_partial"]
    fields.extend(("model_outliers_excluded", "hitls_outliers_excluded"))
    return pd.DataFrame(comparison_rows, columns=fields)


def _timing_rows(
    runs: list[Path], participants: list[dict], *,
    hitls_scope: str | None = None, observations: list[dict] | None = None,
    model_gate_exclusions: dict[str, float] | None = None,
    model_observations: list[dict] | None = None,
    use_observed_scenario_end: bool = False,
    model_alignment_overrides: dict[str, list[dict]] | None = None,
    observed_procedure_rows: list[dict] | None = None,
) -> list[dict]:
    metric_order = ["aligned_scenario", *PROCEDURE_ORDER, TIMING_OTHER_PROCEDURE]
    model = {metric: [] for metric in metric_order}
    human = {metric: [] for metric in metric_order}
    observed_model = {metric: [] for metric in metric_order[1:]}
    observed_human = {metric: [] for metric in metric_order[1:]}
    endpoint_procedures = set()

    for run in runs:
        override = (model_alignment_overrides or {}).get(run.name)
        path = run / "team-analyzer" / "cassandra_converted.csv"
        events = _aligned_events(path) if override is None else override
        timing = _sum_timing_intervals(events)
        endpoint = "gear_handle_up" if timing else "unalignable"
        endpoint_fields = {}
        if override is not None:
            if timing:
                endpoint = "matched_hitls_last_task"
                for metric in metric_order[1:]:
                    if observed_procedure_rows is not None and timing[metric] > 0:
                        observed_model[metric].append(timing[metric])
                    if timing[metric] <= 0:
                        timing[metric] = None
                last = override[-1]
                endpoint_fields = {f"endpoint_{key}": last[key] for key in ("procedure", "task_object", "value")}
                endpoint_fields["endpoint_task"] = endpoint_fields.pop("endpoint_task_object")
            else:
                endpoint = "matched_task_unavailable"
        if model_observations is not None:
            model_observations.append({
                "source": run.name, "endpoint": endpoint, **endpoint_fields,
                "te_productions_per_min": _te_production_rate(path, events),
                **(timing or dict.fromkeys(metric_order)),
            })
        if timing is None:
            continue
        if model_gate_exclusions is not None:
            model_gate_exclusions[run.name] = timing["engine_fire_gate_excluded_s"]
        for metric, value in timing.items():
            if metric in model and value is not None:
                model[metric].append(float(value))

    scenarios = [
        (item["participant"], filename)
        for item in participants for filename in item["scenario_files"]
    ]
    if hitls_scope == "TARS" and any(
        item["participant"] == "P15" and not item["scenario_files"] for item in participants
    ):
        scenarios.append(("P15", ""))
    alternate_endpoints = set()
    seen_sources = set()
    for pid, scenario_file in sorted(scenarios):
        path = _hitls_recording_path(HITLS, pid, scenario_file)
        bounds = None
        use_backup = pid == "P15" and not scenario_file
        if use_backup:
            path = HITLS / pid / "P15_ingescape_backup_1.log"
        elif hitls_scope == "TARS" and (pid, scenario_file) == (
            "P02", "scenario_07_TARS_24L_ingescape.csv",
        ):
            recovered = HITLS / pid / "Part_1_ingescape.csv"
            if recovered.is_file():
                path = recovered
                bounds = P02_TARS_TIMING_BOUNDS
        if path in seen_sources:
            continue
        seen_sources.add(path)
        events = []
        if path.is_file():
            events = (
                _backup_timing_events(path, *P15_TARS_BACKUP_WINDOW)
                if use_backup else _current_state_events(path, bounds=bounds)
            )
        included = _align_timing_events(
            events, allow_partial=use_observed_scenario_end,
            allow_checklist_end=not use_observed_scenario_end
            and (pid, scenario_file) in TARS_CHECKLIST_TIMING_ENDPOINTS,
        )
        if use_observed_scenario_end and included and included[-1]["timestamp"] <= included[0]["timestamp"]:
            included = None
        timing = _sum_timing_intervals(included)
        endpoint = (
            "gear_handle_up" if _is_timing_endpoint(included[-1])
            else "last_recorded_task" if use_observed_scenario_end else "checklist_start"
        ) if included else ("unalignable" if path.is_file() else "missing_recording")
        if timing is not None and endpoint != "gear_handle_up":
            alternate_endpoints.add(endpoint)
            if use_observed_scenario_end:
                endpoint_procedure = included[-1]["procedure"]
                if endpoint_procedure not in PROCEDURE_ORDER:
                    endpoint_procedure = TIMING_OTHER_PROCEDURE
                endpoint_procedures.add(endpoint_procedure)
                for metric in metric_order[1:]:
                    if observed_procedure_rows is not None and timing[metric] > 0:
                        observed_human[metric].append(timing[metric])
                    if timing[metric] <= 0 or (observed_procedure_rows is None and metric == endpoint_procedure):
                        timing[metric] = None
        if observations is not None:
            last = included[-1] if included else {}
            observations.append({
                "participant": pid, "listed_scenario": scenario_file,
                "source": str(path.relative_to(HITLS)), "endpoint": endpoint,
                "endpoint_procedure": last.get("procedure"),
                "endpoint_task": last.get("task_object"),
                "endpoint_value": last.get("value"),
                **(timing or dict.fromkeys((
                    *metric_order, "raw_aligned_scenario_s", "engine_fire_gate_excluded_s",
                ))),
            })
        if timing is not None:
            for metric in metric_order:
                if timing[metric] is not None:
                    human[metric].append(float(timing[metric]))

    labels = {
        "aligned_scenario": "Aligned scenario through gear-up or last recorded HITLS task onset (s)"
        if "last_recorded_task" in alternate_endpoints else
        "Aligned scenario with HITLS checklist-start fallbacks (s)"
        if "checklist_start" in alternate_endpoints else (
            "Aligned scenario: BEFORE TAKEOFF start to AFTER TAKEOFF "
            "LANDING GEAR Handle/UP onset (s)"
        ),
        **{procedure: f"{procedure} elapsed time (s)" for procedure in metric_order[1:]},
    }
    if observed_procedure_rows is not None:
        for metric in metric_order[1:]:
            if observed_model[metric] and observed_human[metric]:
                label = labels[metric]
                if metric in endpoint_procedures:
                    label = f"{metric}\n(to shared endpoint)"
                observed_procedure_rows.append(
                    _comparison_row("timing", label, observed_model[metric], observed_human[metric]),
                )
    return [
        _comparison_row("timing", labels[metric], model[metric], human[metric])
        for metric in metric_order
        if model[metric] and human[metric]
        and (metric == "aligned_scenario" or any(model[metric]) or any(human[metric]))
    ]


def _task_timing_frame(
    runs: list[Path], participants: list[dict], *,
    hitls_scope: str | None = None,
    exclude_outliers: bool = True, exclusions: list[dict] | None = None,
    observations: list[dict] | None = None,
    model_alignment_overrides: dict[str, list[dict]] | None = None,
) -> pd.DataFrame:
    """Build one MITLS-vs-HITLS timing row per aligned scenario task."""
    samples: dict[str, dict[tuple[str, str, str], list[tuple[str, float]]]] = {
        "model": {},
        "human": {},
    }
    labels: dict[tuple[str, str, str], tuple[str, str, str]] = {}
    encountered: list[tuple[str, str, str]] = []

    def add(side: str, source: str, task_rows: list[dict]) -> None:
        for row in task_rows:
            display = (
                row["procedure"].strip(),
                row["task_object"].strip(),
                row["task_value"].strip(),
            )
            if display[0] not in PROCEDURE_ORDER:
                continue
            key = (display[0].upper(), display[1].casefold(), display[2].casefold())
            if key not in labels:
                labels[key] = display
                encountered.append(key)
            samples[side].setdefault(key, []).append((source, float(row["duration_s"])))

    for run in runs:
        add(
            "model",
            run.name,
            _stream_task_durations(
                run / "team-analyzer" / "cassandra_converted.csv",
                aligned_events=(model_alignment_overrides or {}).get(run.name),
            ),
        )
    seen_recordings = set()
    for pid, scenario_file in _hitls_scenarios(participants, hitls_scope):
        scenario_path = _hitls_recording_path(HITLS, pid, scenario_file)
        if scenario_path in seen_recordings or not scenario_path.is_file():
            continue
        seen_recordings.add(scenario_path)
        add(
            "human", f"{pid}/{scenario_path.name}",
            _stream_task_durations(scenario_path, allow_partial=True),
        )

    procedure_rank = {name: index for index, name in enumerate(PROCEDURE_ORDER)}
    encounter_rank = {key: index for index, key in enumerate(encountered)}
    ordered_keys = sorted(
        labels,
        key=lambda key: (
            procedure_rank.get(labels[key][0], len(PROCEDURE_ORDER)),
            encounter_rank[key],
        ),
    )
    rows = []
    for key in ordered_keys:
        procedure, task_object, task_value = labels[key]
        retained = {}
        excluded_counts = {}
        hitls_participant_ids = set()
        for side, label in (("model", "MITLS"), ("human", "HITLS")):
            occurrences = samples[side].get(key, [])
            flags = outlier_mask([value for _, value in occurrences], exclude_outliers)
            retained[side] = []
            excluded_counts[side] = int(flags.sum())
            for (source, value), flagged in zip(occurrences, flags):
                if observations is not None:
                    observations.append({
                        "side": label, "source": source, "procedure": procedure,
                        "task_object": task_object, "task_value": task_value,
                        "duration_s": value, "excluded_outlier": bool(flagged),
                    })
                if not flagged:
                    retained[side].append(value)
                    if side == "human":
                        hitls_participant_ids.add(source.split("/", 1)[0])
                elif exclusions is not None:
                    exclusions.append({
                        "side": label, "source": source, "procedure": procedure,
                        "task_object": task_object, "task_value": task_value,
                        "duration_s": value,
                    })
        comparison = _comparison_row(
            "task_timing",
            f"{task_object} / {task_value}",
            retained["model"],
            retained["human"],
        )
        rows.append({
            "procedure": procedure,
            "task_object": task_object,
            "task_value": task_value,
            **comparison,
            "hitls_participants_n": len(hitls_participant_ids),
            "model_outliers_excluded": excluded_counts["model"],
            "hitls_outliers_excluded": excluded_counts["human"],
        })
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["procedure", "model_n", "hitls_n"])


def _load_tlx(
    participant_ids: set[str], base_condition: str, observations: list[dict] | None = None,
) -> dict[str, list[float]]:
    metrics = {key: [] for key in (
        "weighted_score", "mental_demand", "physical_demand", "temporal_demand"
    )}
    subscales = [
        "mental_demand", "physical_demand", "temporal_demand",
        "performance", "effort", "frustration",
    ]
    for pid in sorted(participant_ids):
        candidates = [HITLS / pid / "HAT_study.csv", HITLS / pid / f"{pid}_HAT_study.csv"]
        path = next((candidate for candidate in candidates if candidate.is_file()), None)
        if path is None:
            continue
        with path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        weights = {key: 0 for key in subscales}
        for row in rows:
            if row.get("questionnaire_id") == "nasa_tlx_subscale_ranking" and row.get("condition") == "after_familiarization":
                winner = row.get("value", "").strip().lower().replace(" ", "_")
                if winner in weights:
                    weights[winner] += 1
        ratings = {}
        for row in rows:
            if row.get("questionnaire_id") != "nasa_tlx_evaluation" or row.get("condition") != base_condition:
                continue
            key = row.get("question_id", "").strip().lower()
            if key in subscales:
                try:
                    ratings[key] = float(row.get("value", "")) * 5.0
                except ValueError:
                    pass
        if not ratings:
            continue
        weighted = sum(weights[key] * ratings.get(key, 0.0) for key in subscales) / 15.0
        metrics["weighted_score"].append(weighted)
        for key in metrics:
            if key != "weighted_score" and key in ratings:
                metrics[key].append(ratings[key])
        if observations is not None:
            complete = sum(weights.values()) == 15 and all(
                0 <= ratings.get(subscale, np.nan) <= 100 for subscale in subscales
            )
            recorded = {"weighted_score": weighted if complete else np.nan}
            recorded.update({key: ratings.get(key, np.nan) for key in subscales})
            for key, value in recorded.items():
                observations.append({
                    "side": "HITLS", "unit_id": pid, "metric": key,
                    "value": value if 0 <= value <= 100 else np.nan,
                })
    return metrics


def _workload_rows(
    runs: list[Path], participants: list[dict], base_condition: str,
    observations: list[dict] | None = None,
    model_trace_bounds: dict[str, tuple[float, float] | None] | None = None,
) -> list[dict]:
    model = {key: [] for key in ("Overall", "Cognitive", "Perceptual", "Motor")}
    mapping = dict(zip(model, ("weighted_score", "mental_demand", "temporal_demand", "physical_demand")))
    for run in runs:
        path = run / "workload_analyzer" / "results_mental_workload.txt"
        frame = pd.read_csv(path, sep="\t")
        if model_trace_bounds and run.name in model_trace_bounds:
            bounds = model_trace_bounds[run.name]
            if bounds is None:
                continue
            times = frame["ClockTime(s)_UtilizationValuesFrom:"]
            frame = frame[times.ge(bounds[0]) & times.lt(bounds[1])]
            if frame.empty:
                continue
        for key in model:
            column = "Overall_Utilization" if key == "Overall" else f"{key}_SubNetwork"
            model[key].append(float(frame[column].mean() * 100.0))
            if observations is not None:
                observations.append({
                    "side": "MITLS", "unit_id": run.name, "metric": mapping[key],
                    "value": model[key][-1],
                })
    ids = {item["participant"] for item in participants}
    human = _load_tlx(ids, base_condition, observations)
    pairs = [
        ("Overall utilization (%) vs NASA-TLX weighted score", model["Overall"], human["weighted_score"]),
        ("Cognitive utilization (%) vs Mental Demand", model["Cognitive"], human["mental_demand"]),
        ("Perceptual utilization (%) vs Temporal Demand", model["Perceptual"], human["temporal_demand"]),
        ("Motor utilization (%) vs Physical Demand", model["Motor"], human["physical_demand"]),
    ]
    return [_comparison_row("workload", label, m_values, h_values) for label, m_values, h_values in pairs]


def _crosscheck_comparisons(summary: pd.DataFrame) -> list[dict]:
    def rates(source: str, method: str) -> list[float]:
        return summary.loc[
            (summary["source"] == source) & (summary["method"] == method),
            "rate_pct",
        ].dropna().tolist()

    model_gaze, human_gaze = rates("MITLS", "gaze"), rates("HITLS", "gaze")
    model_decisions = rates("MITLS", "production_decision")
    rows = []
    if model_gaze or human_gaze:
        rows.append(_comparison_row("crosscheck", "Gaze-based crosschecked tasks (%)", model_gaze, human_gaze))
    if model_decisions:
        rows.append(_comparison_row("crosscheck_decision", "Explicit crosscheck decisions (%)", model_decisions, []))
    return rows


def _aoi_exclusion_note(frame: pd.DataFrame, enabled: bool) -> str:
    return exclusion_label(
        enabled, int(frame["model_outliers_excluded"].sum()), int(frame["hitls_outliers_excluded"].sum()),
    )


def _plot_domain(
    frame: pd.DataFrame, domain: str, output: Path, *, exclude_outliers: bool = True,
) -> None:
    data = frame[frame["domain"] == domain]
    if data.empty:
        return
    if domain in {"action_latency", "crosscheck", "crosscheck_decision"}:
        return  # These domains have dedicated figures.
    if domain == "timing":
        _plot_timing(data, output)
        return
    x = np.arange(len(data))
    width = 0.36
    fig, ax = plt.subplots(figsize=(max(7, len(data) * 1.8), 4.8))
    ax.bar(x - width / 2, data["model_mean"], width, yerr=data["model_sd"], label="MITLS", color="#D65F5F", capsize=4)
    ax.bar(x + width / 2, data["hitls_mean"], width, yerr=data["hitls_sd"], label="HITLS", color="#4878CF", capsize=4)
    ax.set_xticks(x)
    ax.set_xticklabels(data["metric"], rotation=25, ha="right", fontsize=8)
    title = "AoI gaze time" if domain == "eye_movement" else domain.replace("_", " ").title()
    title = f"{title}: MITLS vs HITLS"
    if domain == "eye_movement":
        title += "\n" + _aoi_exclusion_note(data, exclude_outliers)
        ax.set_ylabel("Share of scenario time (%)")
    ax.set_title(title)
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_crosscheck(rows: list[dict], hitls_condition: str, output: Path) -> None:
    if not rows:
        return

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    width = 0.32
    tick_labels = {
        "crosscheck": "Gaze-based\nAssessable task windows",
        "crosscheck_decision": "Production-based\nExplicit yes/no decisions",
    }
    legend_labels = set()
    for x, row in enumerate(rows):
        both_sources = row["model_n"] and row["hitls_n"]
        for side, offset, color, label in (
            ("model", -width / 2, "#D65F5F", "MITLS"),
            ("hitls", width / 2, "#4878CF", f"HITLS ({hitls_condition})"),
        ):
            n = row[f"{side}_n"]
            if not n:
                continue
            mean = row[f"{side}_mean"]
            sd = row[f"{side}_sd"]
            bars = ax.bar(
                x + (offset if both_sources else 0), mean, width,
                yerr=sd if np.isfinite(sd) else None, capsize=4, color=color,
                label=label if label not in legend_labels else None, zorder=3,
            )
            legend_labels.add(label)
            ax.bar_label(bars, labels=[f"{mean:.1f}% · n={n}"], padding=4, fontsize=9)

    ax.set_xticks(range(len(rows)), [tick_labels[row["domain"]] for row in rows])
    ax.set_title("Task crosschecks")
    ax.set_ylabel("Mean crosscheck rate (%)")
    ax.margins(y=0.12)
    ax.set_ylim(bottom=0)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.set_xlim(-0.5, len(rows) - 0.5)
    ax.yaxis.grid(alpha=0.2, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper right", frameon=False)
    caption = "Error bars show SD across MITLS replications or HITLS participants."
    if any(row["domain"] == "crosscheck_decision" for row in rows):
        caption += "\nProduction decisions are recorded in MITLS only."
    ax.set_xlabel(caption, fontsize=9, labelpad=12)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def _plot_timing(data: pd.DataFrame, output: Path, *, shared_endpoint: bool = False) -> None:
    """Render grouped scenario and procedure durations."""
    def duration_label(value: float) -> str:
        return f"{value:.3f}" if abs(value) < 1.0 else f"{value:.1f}"

    total = data.iloc[[0]]
    procedures = data.iloc[1:].copy()
    procedures["short_label"] = (
        procedures["metric"]
        .str.replace(" elapsed time (s)", "", regex=False)
        .str.replace("ENG FAILURE DURING TAKEOFF", "ENG FAILURE\nDURING TAKEOFF", regex=False)
    )

    fig = plt.figure(figsize=(14, 7))
    grid = fig.add_gridspec(1, 2, width_ratios=[0.8, 2.2], wspace=0.35)
    total_ax = fig.add_subplot(grid[0, 0])
    procedure_ax = fig.add_subplot(grid[0, 1])

    total_values = [float(total["model_mean"].iloc[0]), float(total["hitls_mean"].iloc[0])]
    total_errors = [float(total["model_sd"].iloc[0]), float(total["hitls_sd"].iloc[0])]
    total_bars = total_ax.bar(
        [0, 1], total_values, yerr=total_errors, capsize=5,
        color=["#D65F5F", "#4878CF"], width=0.62,
    )
    total_ax.set_xticks([0, 1], ["MITLS", "HITLS"])
    total_ax.set_ylabel("Duration (s)")
    mixed_endpoints = "checklist-start fallbacks" in total["metric"].iloc[0]
    last_onset_endpoints = "last recorded HITLS task onset" in total["metric"].iloc[0]
    endpoint_label = (
        "Both runs through the same\nlast recorded HITLS task onset" if shared_endpoint else
        "HITLS through gear-up or\nlast recorded task onset" if last_onset_endpoints else
        "HITLS includes checklist-start\nfallbacks before gear-handle onset" if mixed_endpoints else
        "BEFORE TAKEOFF start → AFTER TAKEOFF\nLANDING GEAR Handle/UP onset"
    )
    total_ax.set_title(
        ("Aligned scenario duration (gate excluded)\n" if EXCLUDE_ENGINE_FIRE_CHECKLIST_GATE_FROM_TIMING
         else "Aligned scenario duration\n")
        + endpoint_label,
        fontsize=10,
    )
    for bar, value in zip(total_bars, total_values):
        total_ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(total_values) * 0.025,
            f"{value:.1f}s",
            ha="center", va="bottom", fontsize=9,
        )

    y = np.arange(len(procedures))
    height = 0.36
    model_bars = procedure_ax.barh(
        y - height / 2,
        procedures["model_mean"],
        height,
        xerr=procedures["model_sd"],
        capsize=3,
        label="MITLS",
        color="#D65F5F",
    )
    hitls_bars = procedure_ax.barh(
        y + height / 2,
        procedures["hitls_mean"],
        height,
        xerr=procedures["hitls_sd"],
        capsize=3,
        label="HITLS",
        color="#4878CF",
    )
    procedure_ax.set_yticks(y, procedures["short_label"])
    procedure_ax.invert_yaxis()
    procedure_ax.set_xlabel("Elapsed time assigned to procedure (s)")
    procedure_ax.set_title(
        "Procedure durations within the matched scenario window" if shared_endpoint else
        "Procedure durations from eligible recorded intervals"
        if last_onset_endpoints else "Procedure times add up to the scenario duration"
    )
    procedure_ax.legend(loc="lower right")
    max_value = max(1.0, procedures["model_mean"].max(), procedures["hitls_mean"].max())
    procedure_ax.set_xlim(0, max_value * 1.28)
    for bars, values in (
        (model_bars, procedures["model_mean"]),
        (hitls_bars, procedures["hitls_mean"]),
    ):
        for bar, value in zip(bars, values):
            procedure_ax.text(
                bar.get_width() + max_value * 0.015,
                bar.get_y() + bar.get_height() / 2,
                duration_label(float(value)),
                va="center", fontsize=8,
            )

    for axis in (total_ax, procedure_ax):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="x" if axis is procedure_ax else "y", alpha=0.2)
    fig.suptitle("Timing Validation — MITLS vs HITLS", fontsize=14, fontweight="bold")
    fig.subplots_adjust(top=0.84, left=0.08, right=0.97, bottom=0.10)
    fig.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_task_timing(
    task_frame: pd.DataFrame, output_dir: Path, *, exclude_outliers: bool = True,
    outliers: pd.DataFrame | None = None,
) -> None:
    """Write one task-duration comparison figure for each procedure."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for procedure in PROCEDURE_ORDER:
        data = task_frame[task_frame["procedure"] == procedure].copy()
        if data.empty:
            continue
        y = np.arange(len(data))
        height = 0.36
        model_values = data["model_mean"].fillna(0.0).to_numpy()
        human_values = data["hitls_mean"].fillna(0.0).to_numpy()
        model_errors = data["model_sd"].fillna(0.0).to_numpy()
        human_errors = data["hitls_sd"].fillna(0.0).to_numpy()
        labels = []
        for row in data.itertuples(index=False):
            label = f"{row.task_object}\n{row.task_value}"
            if exclude_outliers:
                label += "\n" + excluded_counts_label(
                    int(row.model_outliers_excluded), int(row.hitls_outliers_excluded),
                )
            labels.append(label)

        row_height = 0.9 if exclude_outliers else 0.72
        fig_height = max(4.5, row_height * len(data) + 1.8)
        fig, ax = plt.subplots(figsize=(11, fig_height))
        model_bars = ax.barh(
            y - height / 2, model_values, height,
            xerr=model_errors, capsize=3, color="#D65F5F", label="MITLS",
        )
        human_bars = ax.barh(
            y + height / 2, human_values, height,
            xerr=human_errors, capsize=3, color="#4878CF", label="HITLS",
        )
        excluded_values = []
        if exclude_outliers and outliers is not None and not outliers.empty:
            positions = {
                (row.task_object, row.task_value): index
                for index, row in enumerate(data.itertuples(index=False))
            }
            for row in outliers.loc[outliers["procedure"] == procedure].itertuples(index=False):
                position = positions.get((row.task_object, row.task_value))
                if position is not None:
                    offset = -height / 2 if row.side == "MITLS" else height / 2
                    ax.scatter(
                        row.duration_s, position + offset, s=46,
                        label=None if excluded_values else OUTLIER_LABEL, **OUTLIER_POINT,
                    )
                    excluded_values.append(row.duration_s)
        ax.set_yticks(y, labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("Task duration: onset to next task onset (s)")
        ax.set_title(f"Task-by-task timing — {procedure}", fontweight="bold")
        subtitle = f"{METHOD} filtering" if exclude_outliers else "Outlier filtering off"
        if procedure == "ENGINE FIRE" and EXCLUDE_ENGINE_FIRE_CHECKLIST_GATE_FROM_TIMING:
            subtitle += " · Checklist / ORDER START gate excluded"
        fig.suptitle(subtitle, fontsize=9)
        ax.legend(loc="lower right")
        ax.grid(axis="x", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)

        max_value = max(
            float(np.max(model_values + model_errors)),
            float(np.max(human_values + human_errors)),
            max(excluded_values, default=0.0),
            1.0,
        )
        ax.set_xlim(0, max_value * 1.16)
        for bars, values, counts in (
            (model_bars, model_values, data["model_n"]),
            (human_bars, human_values, data["hitls_n"]),
        ):
            for bar, value, count in zip(bars, values, counts):
                label = "N/A" if int(count) == 0 else (
                    f"{value:.3f}" if abs(value) < 1.0 else f"{value:.1f}"
                )
                ax.annotate(
                    label,
                    (bar.get_width(), bar.get_y() + bar.get_height() / 2),
                    xytext=(4, 0), textcoords="offset points", va="center", fontsize=7,
                )
        fig.tight_layout()
        slug = re.sub(r"[^a-z0-9]+", "_", procedure.lower()).strip("_")
        fig.savefig(output_dir / f"{slug}_task_timing.png", dpi=160, bbox_inches="tight")
        plt.close(fig)


def _plot_aoi_bars(
    data: pd.DataFrame, title: str, output: Path, aoi_order: list[str], unit: str,
    *, outliers: pd.DataFrame | None = None,
) -> None:
    """Plot one MITLS-vs-HITLS AOI distribution with between-run SD."""
    if data.empty:
        return
    ordered = data.set_index("aoi").reindex(aoi_order)
    x = np.arange(len(aoi_order))
    width = 0.36
    model = ordered["model_mean"].fillna(0.0).to_numpy()
    human = ordered["hitls_mean"].fillna(0.0).to_numpy()
    model_sd = ordered["model_sd"].fillna(0.0).to_numpy()
    human_sd = ordered["hitls_sd"].fillna(0.0).to_numpy()
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.bar(
        x - width / 2, model, width, yerr=model_sd, capsize=3,
        label="MITLS", color="#D65F5F",
    )
    ax.bar(
        x + width / 2, human, width, yerr=human_sd, capsize=3,
        label="HITLS", color="#4878CF",
    )
    if outliers is not None and not outliers.empty:
        positions = {aoi: index for index, aoi in enumerate(aoi_order)}
        centers = outliers["aoi"].map(positions) + np.where(
            outliers["source"] == "MITLS", -width / 2, width / 2,
        )
        ax.scatter(
            centers, outliers["gaze_time_percentage"], s=46, label=OUTLIER_LABEL, **OUTLIER_POINT,
        )
    ax.set_xticks(x, [name.replace("_", "\n") for name in aoi_order])
    ax.set_ylabel(unit)
    ax.set_ylim(bottom=0)
    ax.set_title(title, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_task_aoi_heatmap(
    data: pd.DataFrame, title: str, output: Path, aoi_order: list[str], unit: str,
    *, outliers: pd.DataFrame | None = None,
) -> None:
    """Plot task-level AOI proportions as aligned MITLS/HITLS heatmaps."""
    if data.empty:
        return
    task_meta = (
        data[["task_object", "task_value", "task_order"]]
        .drop_duplicates()
        .sort_values("task_order")
    )
    task_keys = list(zip(task_meta["task_object"], task_meta["task_value"]))
    task_labels = [f"{task_object} / {task_value}" for task_object, task_value in task_keys]

    def matrix(column: str) -> np.ndarray:
        values = {
            (row["task_object"], row["task_value"], row["aoi"]): row[column]
            for _, row in data.iterrows()
        }
        return np.asarray([
            [values.get((task_object, task_value, aoi), np.nan) for aoi in aoi_order]
            for task_object, task_value in task_keys
        ], dtype=float)

    model = matrix("model_mean")
    human = matrix("hitls_mean")
    excluded_by_cell = {}
    if outliers is not None and not outliers.empty:
        excluded_by_cell = outliers.groupby(
            ["source", "task_object", "task_value", "aoi"], sort=False,
        )["gaze_time_percentage"].apply(list).to_dict()
    fig_height = max(5.0, 0.48 * len(task_labels) + 2.3)
    fig, axes = plt.subplots(
        1, 2, figsize=(14, fig_height), sharey=True, constrained_layout=True,
    )
    image = None
    for ax, values, source in zip(axes, (model, human), ("MITLS", "HITLS")):
        image = ax.imshow(values, aspect="auto", vmin=0, vmax=100, cmap="Blues")
        ax.set_xticks(np.arange(len(aoi_order)), [
            name.replace("_", "\n") for name in aoi_order
        ], fontsize=8)
        ax.set_yticks(np.arange(len(task_labels)), task_labels, fontsize=7)
        ax.set_title(source, fontweight="bold")
        ax.set_xlabel("Area of interest")
        for row_index in range(values.shape[0]):
            for column_index in range(values.shape[1]):
                value = values[row_index, column_index]
                excluded = excluded_by_cell.get((
                    source, *task_keys[row_index], aoi_order[column_index],
                ))
                if np.isfinite(value):
                    ax.text(
                        column_index, row_index - (0.18 if excluded else 0), f"{value:.0f}",
                        ha="center", va="center", fontsize=6,
                        color="white" if value >= 55 else "black",
                    )
                if excluded:
                    left, right = column_index - 0.36, column_index + 0.36
                    strip_y = row_index + 0.23
                    ax.plot([left, right], [strip_y, strip_y], color="#D4D8DE",
                            linewidth=2.0, solid_capstyle="butt", zorder=3)
                    if np.isfinite(value):
                        ax.scatter(left + (right - left) * value / 100, strip_y, marker="D",
                                   s=12, color="#27354B", edgecolors="white", linewidths=0.5, zorder=5)
                    ax.scatter(left + (right - left) * np.asarray(excluded) / 100,
                               np.full(len(excluded), strip_y), s=21, **OUTLIER_POINT)
    if image is not None:
        fig.colorbar(image, ax=axes, label=unit, shrink=0.78)
    if excluded_by_cell:
        title += "\nCell strip (0–100%): diamond = retained mean, amber × = excluded"
    fig.suptitle(title, fontweight="bold")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _aoi_task_keys(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[AOI_TASK_KEYS].apply(lambda column: column.str.strip().str.casefold())


def _aoi_task_visibility(model_aoi: pd.DataFrame, human_aoi: pd.DataFrame) -> pd.DataFrame:
    """Hide short rows only when both sides have a sub-threshold median window."""
    durations = []
    for side, frame in (("mitls", model_aoi), ("hitls", human_aoi)):
        median_col, count_col = f"{side}_median_s", f"{side}_windows_n"
        if frame.empty:
            durations.append(pd.DataFrame(columns=[*AOI_TASK_KEYS, median_col, count_col]).set_index(AOI_TASK_KEYS))
            continue
        fields = [*AOI_TASK_KEYS, "observation_id", "window_start_s", "window_end_s", "window_duration_s"]
        tasks = frame.loc[frame["level"] == "task", fields].copy()
        tasks[AOI_TASK_KEYS] = _aoi_task_keys(tasks)
        durations.append(tasks.drop_duplicates().groupby(AOI_TASK_KEYS)["window_duration_s"].agg(
            **{median_col: "median", count_col: "size"},
        ))
    visibility = durations[0].join(durations[1], how="outer").reset_index()
    visibility["hidden_in_task_figures"] = (
        (visibility["mitls_median_s"] < MIN_AOI_TASK_MEDIAN_S)
        & (visibility["hitls_median_s"] < MIN_AOI_TASK_MEDIAN_S)
    )
    return visibility


def _without_short_aoi_tasks(frame: pd.DataFrame, hidden: frozenset[tuple[str, str, str]]) -> pd.DataFrame:
    if frame.empty or not hidden:
        return frame
    keys = pd.MultiIndex.from_frame(_aoi_task_keys(frame))
    return frame.loc[~keys.isin(hidden)]


def _plot_aoi_hierarchy(
    frame: pd.DataFrame, output_dir: Path, *,
    exclude_outliers: bool = True,
    outliers: pd.DataFrame | None = None,
    hidden_tasks: frozenset[tuple[str, str, str]] = frozenset(),
) -> None:
    """Write scenario, procedure, and task-level AOI comparison figures."""
    if frame.empty:
        return
    aoi_order = GAZE_AOI_ORDER
    label = "AoI gaze time"
    unit = "Share of window time (%)"

    def title_with_filter(title: str, data: pd.DataFrame) -> str:
        return title + "\n" + _aoi_exclusion_note(data, exclude_outliers)

    def excluded_for(level: str, procedure: str = "") -> pd.DataFrame | None:
        if not exclude_outliers or outliers is None or outliers.empty:
            return None
        data = outliers.loc[outliers["level"] == level]
        return data.loc[data["procedure"] == procedure] if procedure else data

    scenario = frame[frame["level"] == "scenario"]
    _plot_aoi_bars(
        scenario,
        title_with_filter(f"Aligned scenario {label} — MITLS vs HITLS", scenario),
        output_dir / "scenario_aoi.png", aoi_order, unit,
        outliers=excluded_for("scenario"),
    )
    for procedure in PROCEDURE_ORDER:
        slug = re.sub(r"[^a-z0-9]+", "_", procedure.lower()).strip("_")
        procedure_data = frame[
            (frame["level"] == "procedure") & (frame["procedure"] == procedure)
        ]
        _plot_aoi_bars(
            procedure_data,
            title_with_filter(f"{label} — {procedure}", procedure_data),
            output_dir / "procedures" / f"{slug}_aoi.png", aoi_order, unit,
            outliers=excluded_for("procedure", procedure),
        )
        task_data = frame[
            (frame["level"] == "task") & (frame["procedure"] == procedure)
        ]
        task_data = _without_short_aoi_tasks(task_data, hidden_tasks)
        task_outliers = excluded_for("task", procedure)
        if task_outliers is not None:
            task_outliers = _without_short_aoi_tasks(task_outliers, hidden_tasks)
        task_title = f"Task-level {label} — {procedure}"
        hidden_count = sum(key[0] == procedure.casefold() for key in hidden_tasks)
        if hidden_count:
            task_title += f"\n{hidden_count} hidden · median <{MIN_AOI_TASK_MEDIAN_S:g} s on both sides"
        _plot_task_aoi_heatmap(
            task_data, title_with_filter(task_title, task_data),
            output_dir / "tasks" / f"{slug}_task_aoi.png", aoi_order, unit,
            outliers=task_outliers,
        )


def _plot_hitls_aoi_by_participant(frame: pd.DataFrame, scope: str, output: Path) -> None:
    """Compare each participant's scenario-level gaze distribution."""
    if frame.empty:
        return
    scenario = frame[frame["level"] == "scenario"]
    if scenario.empty:
        return
    aoi_order = GAZE_AOI_ORDER
    counts = scenario.groupby(["participant", "aoi"])["gaze_time_s"].sum().unstack()
    counts = counts.reindex(columns=aoi_order, fill_value=0).fillna(0)
    totals = counts.sum(axis=1)
    proportions = counts.div(totals, axis=0).mul(100)
    proportions = proportions.sort_values("no_intersection", ascending=False)
    partial = set(scenario.loc[scenario["recording_coverage"] == "partial", "participant"])
    labels = [
        f"{pid}{'*' if pid in partial else ''} ({totals[pid]:.1f} s)"
        for pid in proportions.index
    ]
    colors = ["#28698F", "#E6A045", "#5D8A5B", "#AD6482", "#8266AA", "#465363", "#A9ADB4"]
    y = np.arange(len(labels))
    left = np.zeros(len(labels))
    fig, ax = plt.subplots(figsize=(10, max(4, 2.1 + 0.38 * len(labels))), layout="constrained")
    excluded_pairs = set()
    if "excluded_outlier" in scenario:
        excluded_pairs = set(
            scenario.loc[scenario["excluded_outlier"], ["participant", "aoi"]]
            .itertuples(index=False, name=None)
        )
    for aoi, color in zip(aoi_order, colors):
        values = proportions[aoi].to_numpy()
        bars = ax.barh(y, values, left=left, height=.72, color=color,
                       label=aoi.replace("_", " "))
        for participant, bar in zip(proportions.index, bars):
            if (participant, aoi) in excluded_pairs:
                bar.set_edgecolor(OUTLIER_COLOR)
                bar.set_linewidth(2.0)
                bar.set_zorder(4)
        if aoi == "no_intersection":
            ax.bar_label(bars, labels=[f"{value:.1f}%" if value >= 6 else "" for value in values],
                         label_type="center", color="white", fontsize=9)
        left += values
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of scenario time (%)" + ("\n* Partial recording window" if partial else ""))
    ax.set_ylabel("Participant (scenario seconds)")
    ax.set_title(f"HITLS {scope} · AoI gaze time by participant", fontweight="bold")
    handles, labels_legend = ax.get_legend_handles_labels()
    if excluded_pairs:
        handles.append(Patch(facecolor="none", edgecolor=OUTLIER_COLOR, linewidth=2))
        labels_legend.append("Contains an excluded share")
    ax.legend(handles, labels_legend, loc="upper center", bbox_to_anchor=(.5, -.12), ncols=3, frameon=False)
    ax.spines[["left", "right", "top"]].set_visible(False)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def run_condition_validation(
    model_condition: str | None,
    hitls_condition: str,
    n_reps: int | None = None,
    *, exclude_outliers: bool = True, hitls_eye_participant: str | None = None,
    exclude_hitls_eye_participants: Iterable[str] = (),
    model_run: Path | None = None,
    output_parent: Path = VALIDATION_RUNS,
    latest_repetitions: bool = False,
    export_unit_observations: bool = False,
    use_observed_scenario_end: bool = False,
    model_runs: Iterable[Path] | None = None,
    hitls_participants: list[dict] | None = None,
    model_alignment_overrides: dict[str, list[dict]] | None = None,
    hitls_crosscheck_bounds: dict[tuple[str, str], tuple[float, float]] | None = None,
) -> Path:
    """Run all compatible single-condition validation domains."""
    available_hitls = discover_hitls_conditions()
    if hitls_condition not in available_hitls:
        raise ValueError(
            f"Unknown HITLS condition {hitls_condition!r}. Available: {', '.join(available_hitls)}"
        )
    base_condition, runway = _split_hitls_scope(hitls_condition)
    aggregate = None
    if model_runs is not None:
        if model_run is not None or model_condition is not None or n_reps is not None:
            raise ValueError("Explicit model runs cannot be combined with another MITLS selector")
        runs = list(model_runs)
        names = {
            str(_read_first_json(run / "run_metadata.json").get("condition_name") or "").strip()
            for run in runs
        }
        if len(names) != 1 or "" in names:
            raise ValueError("Explicit MITLS runs must have one named condition")
        model_condition = names.pop()
    elif model_run is not None:
        if model_condition is not None or n_reps not in (None, 1):
            raise ValueError("An individual MITLS run cannot be combined with an aggregate or multiple repetitions")
        metadata = _read_first_json(model_run / "run_metadata.json")
        model_condition = str(metadata.get("condition_name") or "").strip()
        if not model_condition:
            raise ValueError(f"No recording condition in MITLS metadata for {model_run.name}")
        runs = [model_run]
    else:
        if model_condition is None:
            raise ValueError("Select a MITLS aggregate or an individual MITLS run")
        model_condition = resolve_mitls_condition(model_condition)
        aggregate, aggregate_manifest, runs = _load_model_runs(
            model_condition, n_reps, latest_repetitions=latest_repetitions,
        )
    participants = _load_hitls_participants(hitls_condition) if hitls_participants is None else hitls_participants
    if not participants:
        raise ValueError(f"No HITLS recordings selected for {hitls_condition}")
    excluded_eye_participants = frozenset(pid.strip().upper() for pid in exclude_hitls_eye_participants)
    eye_candidates = {pid for pid, _ in _hitls_scenarios(participants, hitls_condition)}
    if hitls_eye_participant is not None:
        hitls_eye_participant = hitls_eye_participant.strip().upper()
        if hitls_eye_participant not in eye_candidates:
            raise ValueError(
                f"No HITLS eye-tracking recording is listed for {hitls_eye_participant!r} "
                f"in {hitls_condition}. Available participants: {', '.join(sorted(eye_candidates))}"
            )
        if hitls_eye_participant in excluded_eye_participants:
            raise ValueError(f"HITLS eye-tracking participant {hitls_eye_participant} is both selected and excluded")
    if excluded_eye_participants:
        unknown = excluded_eye_participants - (eye_candidates | {item["participant"] for item in participants})
        if unknown:
            raise ValueError(f"Unknown HITLS eye-tracking exclusions in {hitls_condition}: {', '.join(sorted(unknown))}")
        if not eye_candidates - excluded_eye_participants:
            raise ValueError(f"HITLS eye-tracking exclusions leave no recordings in {hitls_condition}")

    timestamp = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
    model_label = model_run.name if model_run is not None else model_condition
    safe_pair = f"{model_label}_vs_{hitls_condition}".replace("/", "-")
    if hitls_participants is not None and len(participants) == 1:
        safe_pair += f"_{participants[0]['participant']}"
    if hitls_eye_participant is not None:
        safe_pair += f"_eye-{hitls_eye_participant}"
    if excluded_eye_participants:
        safe_pair += "_eye-excl-" + "-".join(sorted(excluded_eye_participants))
    output = output_parent / f"{safe_pair}_{timestamp}"
    figures = output / "figures"

    timing_observations = []
    model_timing_observations = [] if export_unit_observations else None
    model_gate_exclusions = {}
    observed_procedure_rows = [] if model_alignment_overrides else None
    rows = _timing_rows(
        runs, participants, hitls_scope=hitls_condition, observations=timing_observations,
        model_gate_exclusions=model_gate_exclusions, model_observations=model_timing_observations,
        use_observed_scenario_end=use_observed_scenario_end,
        model_alignment_overrides=model_alignment_overrides,
        observed_procedure_rows=observed_procedure_rows,
    )
    task_participants = participants
    gear_endpoint_scenarios = None
    matched_hitls_scenarios = set(hitls_crosscheck_bounds or {})
    partial_hitls_scenarios = set()
    if use_observed_scenario_end:
        gear_endpoint_scenarios = {
            (row["participant"], row["listed_scenario"]) for row in timing_observations
            if row["endpoint"] == "gear_handle_up"
        }
        partial_hitls_scenarios = {
            (row["participant"], row["listed_scenario"]) for row in timing_observations
            if row["endpoint"] == "last_recorded_task"
        }
        eligible_task_scenarios = gear_endpoint_scenarios | partial_hitls_scenarios
        task_participants = []
        for item in participants:
            filenames = [
                name for name in item["scenario_files"]
                if (item["participant"], name) in eligible_task_scenarios
            ]
            if filenames:
                task_participants.append({**item, "scenario_files": filenames})

    hitls_relabelled_by_scenario = {}
    hitls_aoi_coverage = {}
    mitls_gaze_alignment = {}
    model_aoi, human_aoi, aoi_comparisons = _aoi_hierarchy_frames(
        runs, participants, hitls_scope=hitls_condition,
        hitls_eye_participant=hitls_eye_participant,
        excluded_eye_participants=excluded_eye_participants,
        hitls_relabelled_by_scenario=hitls_relabelled_by_scenario,
        hitls_coverage=hitls_aoi_coverage,
        mitls_gaze_alignment=mitls_gaze_alignment,
        exclude_outliers=exclude_outliers,
        gear_endpoint_scenarios=gear_endpoint_scenarios,
        model_alignment_overrides=model_alignment_overrides,
        matched_hitls_scenarios=matched_hitls_scenarios,
    )
    if human_aoi.empty and (hitls_eye_participant is not None or excluded_eye_participants):
        details = ", ".join(f"{name}: {status}" for name, status in hitls_aoi_coverage.items())
        selection = hitls_eye_participant or "the remaining participants"
        raise ValueError(
            f"No usable HITLS gaze for {selection} in {hitls_condition}"
            + (f" ({details})" if details else "")
        )
    figures.mkdir(parents=True, exist_ok=False)
    pd.DataFrame.from_dict(mitls_gaze_alignment, orient="index").rename_axis(
        "observation_id"
    ).to_csv(output / "mitls_gaze_clock_alignment.csv")
    hitls_relabelled_samples = sum(hitls_relabelled_by_scenario.values())
    model_aoi.to_csv(output / "aoi_hierarchy_mitls.csv", index=False)
    human_aoi.to_csv(output / "aoi_hierarchy_hitls.csv", index=False)
    aoi_comparisons.to_csv(output / "aoi_hierarchy_comparison.csv", index=False)
    task_visibility = _aoi_task_visibility(model_aoi, human_aoi)
    task_visibility.to_csv(output / "aoi_task_visibility.csv", index=False)
    hidden_aoi_tasks = frozenset(task_visibility.loc[
        task_visibility["hidden_in_task_figures"], AOI_TASK_KEYS
    ].itertuples(index=False, name=None))
    aoi_outliers = pd.concat([
        frame.loc[frame["excluded_outlier"]] for frame in (model_aoi, human_aoi)
    ], ignore_index=True)
    aoi_outliers.to_csv(output / "aoi_hierarchy_outliers.csv", index=False)
    pd.DataFrame(timing_observations).to_csv(output / "hitls_timing_observations.csv", index=False)
    checklist_timing_n = sum(
        row["endpoint"] == "checklist_start" for row in timing_observations
    )
    from model_validation.crosscheck import MIN_FIXATION_S, build_crosscheck_tables, recording_time_origin

    model_crosscheck_bounds = {}
    model_trace_bounds = {}
    for run in runs:
        if run.name not in (model_alignment_overrides or {}):
            continue
        alignment = model_alignment_overrides[run.name]
        if not alignment:
            model_crosscheck_bounds[run.name] = None
            model_trace_bounds[run.name] = None
            continue
        origin = recording_time_origin(run / "team-analyzer" / "cassandra_converted.csv")
        bounds = (alignment[0]["timestamp"] - origin, alignment[-1]["timestamp"] - origin)
        model_crosscheck_bounds[run.name] = bounds
        offset = mitls_gaze_alignment.get(run.name, {}).get("trace_offset_s")
        model_trace_bounds[run.name] = (bounds[0] + offset, bounds[1] + offset) if offset is not None else None
    workload_observations = None
    if base_condition != "TARC":
        workload_observations = [] if export_unit_observations else None
        rows.extend(_workload_rows(runs, participants, base_condition, workload_observations, model_trace_bounds))
    for _, aoi_row in aoi_comparisons[
        aoi_comparisons["level"] == "scenario"
    ].iterrows():
        summary_row = aoi_row.to_dict()
        summary_row.update({
            "domain": "eye_movement",
            "metric": f"Aligned scenario — {aoi_row['aoi']} gaze time share (%)",
        })
        rows.append(summary_row)
    eye_participants = [
        {
            **item,
            "scenario_files": [
                name for name in item["scenario_files"]
                if runway is None or re.search(rf"_{runway}(?:_|\.)", name)
            ],
        }
        for item in participants
        if item["participant"] not in excluded_eye_participants
        and (hitls_eye_participant is None or item["participant"] == hitls_eye_participant)
    ]
    crosscheck_tasks, crosscheck_summary = build_crosscheck_tables(
        runs, eye_participants, base_condition, HITLS, mitls_gaze_alignment,
        analyze_missing_hitls=hitls_participants is not None,
        model_bounds=model_crosscheck_bounds, hitls_bounds=hitls_crosscheck_bounds,
    )
    crosscheck_tasks.to_csv(output / "crosscheck_task_observations.csv", index=False)
    crosscheck_summary.to_csv(output / "crosscheck_observation_summary.csv", index=False)
    crosscheck_comparisons = _crosscheck_comparisons(crosscheck_summary)
    rows.extend(crosscheck_comparisons)
    comparisons = pd.DataFrame(rows)
    comparisons.to_csv(output / "condition_comparison_metrics.csv", index=False)
    task_runs = [run for run in runs if (model_alignment_overrides or {}).get(run.name) != []]
    task_exclusions = []
    task_observations = [] if export_unit_observations else None
    task_comparisons = _task_timing_frame(
        task_runs, task_participants, hitls_scope=hitls_condition,
        exclude_outliers=exclude_outliers, exclusions=task_exclusions,
        observations=task_observations,
        model_alignment_overrides=model_alignment_overrides,
    )
    if export_unit_observations:
        pd.DataFrame(model_timing_observations).to_csv(output / "mitls_timing_observations.csv", index=False)
        if workload_observations is not None:
            pd.DataFrame(workload_observations).to_csv(output / "workload_observations.csv", index=False)
        pd.DataFrame(task_observations, columns=[
            "side", "source", "procedure", "task_object", "task_value",
            "duration_s", "excluded_outlier",
        ]).to_csv(output / "task_timing_observations.csv", index=False)
    task_comparisons.to_csv(output / "task_timing_comparison.csv", index=False)
    task_outliers = pd.DataFrame(task_exclusions, columns=[
        "side", "source", "procedure", "task_object", "task_value", "duration_s",
    ])
    task_outliers.to_csv(output / "task_timing_outliers.csv", index=False)

    from model_validation.action_latency import (
        analyze_action_latency,
        format_action_mapping_summary,
        plot_action_latency,
    )
    timeline_tasks = []
    action_observations, action_comparisons, unmapped_actions = analyze_action_latency(
        task_runs, task_participants, HITLS, exclude_outliers=exclude_outliers, timeline_tasks=timeline_tasks,
        model_alignment_overrides=model_alignment_overrides, hitls_partial_scenarios=partial_hitls_scenarios,
    )
    action_observations.to_csv(output / "action_latency_observations.csv", index=False)
    action_comparisons.to_csv(output / "action_latency_comparison.csv", index=False)
    unmapped_actions.to_csv(output / "action_latency_unmapped_tasks.csv", index=False)
    timeline_task_frame = pd.DataFrame(timeline_tasks)
    timeline_task_frame.to_csv(output / "task_timeline_observations.csv", index=False)
    from model_validation.timeline_compare import write_timeline_compare

    write_timeline_compare(
        output, action_observations, timeline_task_frame, scope=f"HITLS {hitls_condition}",
    )
    action_mapping_summary = format_action_mapping_summary(
        action_observations,
        expected_model_runs=len(task_runs),
        exclude_outliers=exclude_outliers,
        expected_hitls_scenarios=sum(
            len(item["scenario_files"]) for item in task_participants
        ),
    )
    (output / "action_latency_mapping_summary.txt").write_text(
        action_mapping_summary, encoding="utf-8"
    )
    print("\n" + action_mapping_summary)

    if not action_comparisons.empty:
        action_summary_rows = []
        for _, action_row in action_comparisons.iterrows():
            component = str(action_row.get("component", "") or "")
            component_text = f" [{component}]" if component else ""
            action_summary_rows.append({
                "domain": "action_latency",
                "metric": (
                    f"{action_row['procedure']} — {action_row['task_object']} / "
                    f"{action_row['task_value']}{component_text} latency (s)"
                ),
                "model_n": action_row["model_n"],
                "model_mean": action_row["model_mean"],
                "model_sd": action_row["model_sd"],
                "model_outliers_excluded": action_row["model_outliers_excluded"],
                "hitls_n": action_row["hitls_n"],
                "hitls_mean": action_row["hitls_mean"],
                "hitls_sd": action_row["hitls_sd"],
                "hitls_outliers_excluded": action_row["hitls_outliers_excluded"],
                "nmae": action_row["nmae"],
                "mann_whitney_p": action_row["mann_whitney_p"],
            })
        comparisons = pd.concat(
            [comparisons, pd.DataFrame(action_summary_rows)], ignore_index=True
        )
        comparisons.to_csv(output / "condition_comparison_metrics.csv", index=False)

    for domain in comparisons["domain"].unique():
        if domain == "timing" and observed_procedure_rows is not None:
            plot_data = pd.DataFrame([rows[0], *observed_procedure_rows])
            plot_data[[
                "metric", "model_mean", "model_sd", "model_n", "hitls_mean", "hitls_sd", "hitls_n",
            ]].to_csv(output / "timing_plot_values.csv", index=False)
            _plot_timing(plot_data, figures / "timing_comparison.png", shared_endpoint=True)
            continue
        _plot_domain(
            comparisons, domain, figures / f"{domain}_comparison.png",
            exclude_outliers=exclude_outliers,
        )
    _plot_crosscheck(crosscheck_comparisons, hitls_condition, figures / "crosscheck_comparison.png")
    if not task_comparisons.empty:
        _plot_task_timing(
            task_comparisons, figures / "task_timing", exclude_outliers=exclude_outliers,
            outliers=task_outliers,
        )
    _plot_aoi_hierarchy(
        aoi_comparisons, figures / "aoi_hierarchy", exclude_outliers=exclude_outliers,
        outliers=aoi_outliers, hidden_tasks=hidden_aoi_tasks,
    )
    eye_scope = " / ".join(filter(None, (hitls_condition, hitls_eye_participant)))
    if excluded_eye_participants:
        eye_scope += " (excluded " + ", ".join(sorted(excluded_eye_participants)) + ")"
    _plot_hitls_aoi_by_participant(
        human_aoi, eye_scope,
        figures / "aoi_hierarchy" / "hitls_aoi_by_participant.png",
    )
    plot_action_latency(
        action_observations,
        action_comparisons,
        figures / "action_latency",
        PROCEDURE_ORDER,
        exclude_outliers=exclude_outliers,
    )

    participant_ids = [item["participant"] for item in participants]
    excluded_by_metric = {
        metric: {
            "MITLS": int(frame.get("model_outliers_excluded", pd.Series(dtype=int)).sum()),
            "HITLS": int(frame.get("hitls_outliers_excluded", pd.Series(dtype=int)).sum()),
        }
        for metric, frame in (
            ("task_timing", task_comparisons), ("action_latency", action_comparisons),
            ("aoi_gaze_time", aoi_comparisons),
        )
    }
    result_manifest = {
        "artifact_type": "single_condition_model_validation",
        "outlier_filtering": {
            "enabled": exclude_outliers,
            "rule": RULE_DESCRIPTION,
            "excluded_observations": excluded_by_metric,
        },
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "model_condition": model_condition,
        "model_aggregate": str(aggregate.relative_to(ROOT)) if aggregate is not None else None,
        "model_run": str(model_run.relative_to(ROOT)) if model_run is not None else None,
        "model_repetitions": len(runs),
        "model_source_runs": [run.name for run in runs],
        "hitls_condition": hitls_condition,
        "hitls_base_condition": base_condition,
        "hitls_runway_filter": runway,
        "hitls_participants": participant_ids,
        "hitls_participant_count": len(participant_ids),
        "hitls_timing_observations": "hitls_timing_observations.csv",
        "hitls_timing_checklist_start_count": checklist_timing_n,
        "hitls_timing_last_recorded_count": sum(
            row["endpoint"] == "last_recorded_task" for row in timing_observations
        ),
        "EXCLUDE_ENGINE_FIRE_CHECKLIST_GATE_FROM_TIMING": EXCLUDE_ENGINE_FIRE_CHECKLIST_GATE_FROM_TIMING,
        "mitls_engine_fire_gate_excluded_s_by_run": model_gate_exclusions,
        "task_timing_rows": len(task_comparisons),
        "task_timing_comparable_rows": int(
            ((task_comparisons["model_n"] > 0) & (task_comparisons["hitls_n"] > 0)).sum()
        ),
        "aoi_hierarchy_observations": {
            "mitls": int(model_aoi["observation_id"].nunique()) if not model_aoi.empty else 0,
            "hitls": int(human_aoi["observation_id"].nunique()) if not human_aoi.empty else 0,
        },
        "hitls_aoi_participants": sorted(human_aoi["participant"].unique()) if not human_aoi.empty else [],
        "hitls_eye_participant_filter": hitls_eye_participant,
        "hitls_eye_participant_exclusions": sorted(excluded_eye_participants),
        "hitls_aoi_coverage": hitls_aoi_coverage,
        "crosscheck": {
            "task_observations": "crosscheck_task_observations.csv",
            "observation_summary": "crosscheck_observation_summary.csv",
            "figure": "figures/crosscheck_comparison.png" if crosscheck_comparisons else None,
            "gaze_minimum_dwell_s": MIN_FIXATION_S,
            "mitls_gaze_proxy": "One encoded visual target, ending at the next attention shift or target encoding",
            "mitls_no_intersection_proxy": "A recorded target outside the mapped cockpit AoIs",
            "mitls_decision_scope": "Explicit yes/no production selections within the current FSM task window",
        },
        "mitls_gaze_clock_alignment": "mitls_gaze_clock_alignment.csv",
        "mitls_gaze_alignment_by_run": mitls_gaze_alignment,
        "aoi_task_figure_filter": {
            "median_window_threshold_s": MIN_AOI_TASK_MEDIAN_S,
            "rule": "Hide task rows only when both MITLS and HITLS medians are below the threshold",
            "hidden_tasks_n": len(hidden_aoi_tasks),
            "audit_file": "aoi_task_visibility.csv",
        },
        "hitls_aoi_gap_filter": {
            "rule": "Relabel no_intersection samples bracketed by the same mapped AoI",
            "exclusive_hit_to_hit_limit_ms": HITLS_AOI_BRIDGE_LIMIT_MS,
            "relabelled_samples": hitls_relabelled_samples,
            "relabelled_samples_by_scenario": hitls_relabelled_by_scenario,
        },
        "aoi_primary_metric": "gaze_time_percentage",
        "aoi_gaze_time": {
            "denominator": "Full aligned window duration",
            "hitls_rule": "Timestamp-weighted samples after same-AoI gap filling; raw shares also exported",
            "hitls_sample_interval_cap_ms": round(MAX_FRAME_GAP_S * 1000),
            "mitls_rule": "Last ACT-R visual target until next recorded target event",
            "untracked": "Time without a usable AoI or no_intersection assignment",
        },
        "aoi_hierarchy_rows": len(aoi_comparisons),
        "aoi_hierarchy_outliers": "aoi_hierarchy_outliers.csv",
        "aoi_hierarchy_comparable_rows": int(
            (
                (aoi_comparisons["model_n"] > 0)
                & (aoi_comparisons["hitls_n"] > 0)
            ).sum()
        ),
        "action_latency_mapping": str(
            (ROOT / "model_validation" / "action_latency_mapping.json").relative_to(ROOT)
        ),
        "action_latency_mapping_summary": "action_latency_mapping_summary.txt",
        "action_latency_timeline": "timeline_compare.html",
        "action_latency_observations": len(action_observations),
        "action_latency_matched_observations": int(
            (action_observations["status"] == "matched").sum()
        ) if not action_observations.empty else 0,
        "action_latency_comparison_rows": len(action_comparisons),
        "action_latency_comparable_rows": int(
            (
                (action_comparisons["model_n"] > 0)
                & (action_comparisons["hitls_n"] > 0)
            ).sum()
        ) if not action_comparisons.empty else 0,
        "action_latency_unmapped_task_observations": len(unmapped_actions),
    }
    if aggregate is not None and export_unit_observations:
        result_manifest["model_manifest_runs"] = aggregate_manifest["source_runs"]
        result_manifest["model_omitted_source_runs"] = [
            name for name in aggregate_manifest["source_runs"]
            if name not in result_manifest["model_source_runs"]
        ]
    (output / "validation_manifest.json").write_text(
        json.dumps(result_manifest, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "SINGLE-CONDITION MODEL VALIDATION",
        "=" * 78,
        f"Generated: {result_manifest['created_at']}",
        f"MITLS condition: {model_condition}",
        (
            f"MITLS individual run: {result_manifest['model_run']}"
            if model_run is not None else
            "MITLS inputs: explicitly selected recordings" if model_runs is not None else
            f"MITLS aggregate: {result_manifest['model_aggregate']}"
        ),
        f"MITLS repetitions: {len(runs)}",
        f"HITLS selection: {hitls_condition}",
        f"HITLS participants ({len(participant_ids)}): {', '.join(participant_ids)}",
        f"HITLS eye-tracking selection: {hitls_eye_participant or 'all available participants'}",
        f"HITLS eye-tracking exclusions (manual): {', '.join(sorted(excluded_eye_participants)) or 'none'}",
        f"Outlier filtering (task timing, action latency, and AoI gaze time): "
        f"{'on' if exclude_outliers else 'off'}",
        f"Outlier rule when enabled: {RULE_DESCRIPTION}",
        "Filtered comparisons describe the retained observations.",
        "Use --no-exclude-outliers to compare against the full samples.",
        "",
        "Timing scope starts with the actual BEFORE TAKEOFF sequence.",
        *([
            "The scenario ends at gear-up onset or the last recorded HITLS task onset.",
            "Early-ending recordings contribute completed procedures and observed task intervals.",
        ] if use_observed_scenario_end else [
            "The scenario ends at the onset of AFTER TAKEOFF / LANDING GEAR Handle / UP.",
        ]),
        *([
            "The timing figure also shows procedure durations observed on both sides before the shared endpoint.",
            "A procedure in progress at the endpoint is labelled as such. Figure data: timing_plot_values.csv",
        ] if observed_procedure_rows is not None else []),
        "Takeoff clearance is the preferred start marker. The last clearance before the endpoint excludes",
        "aborted warm-up fragments. Recordings that begin later use the first",
        "task of their last BEFORE TAKEOFF block. Each interval between task onsets",
        "belongs to the procedure active at its start, even across a procedure change.",
        f"EXCLUDE_ENGINE_FIRE_CHECKLIST_GATE_FROM_TIMING = {EXCLUDE_ENGINE_FIRE_CHECKLIST_GATE_FROM_TIMING}",
        "When enabled, ENGINE FIRE / Checklist / ORDER START contributes no time",
        "to task, procedure, or overall timing. Its original interval is tracked",
        "in the HITLS timing observations and the MITLS exclusion totals in the manifest.",
        *([] if use_observed_scenario_end else [
            "The procedure means add up to the scenario mean for each side.",
        ]),
        ("Available procedures contribute to the timing analysis according to their recorded coverage."
         if use_observed_scenario_end else "Procedures absent from an eligible aligned recording contribute zero time."),
        *([
            f"HITLS timing uses AFTER TAKEOFF / Checklist / ORDER START for {checklist_timing_n} recordings.",
            "These windows end at AFTER TAKEOFF entry and contribute zero AFTER TAKEOFF seconds.",
        ] if checklist_timing_n else []),
        "HITLS timing sources and endpoints: hitls_timing_observations.csv",
        "Task-level durations use onset-to-next-task-onset intervals. The final",
        "LANDING GEAR Handle / UP event is the boundary marker and therefore is",
        "not assigned a duration beyond the requested comparison interval.",
        "AoI gaze-time share is seconds in each AoI divided by the full aligned window.",
        "HITLS uses timestamp-weighted gaze samples. MITLS estimates gaze from the",
        "last recorded ACT-R visual target until the next target event.",
        "Untracked time is reported separately from no_intersection.",
        "Fixation within AoIs retains the event/bout-count analysis separately.",
        "Action latency is task onset to the first mapped command before the next",
        "task onset. HITLS uses pilot/interface events; MITLS uses Cognitive_Model",
        "events only. TARS Agent automation commands are explicitly excluded.",
        "Per-task comparisons are condition-level mean versus mean; repetitions",
        "and participants are retained only as the samples underlying each mean.",
        "",
        "For a runway-specific selection, scenario-level timing, eye movement,",
        "and crosscheck data are filtered by runway.",
        *([] if base_condition == "TARC" else [
            "NASA-TLX is a condition-level measure restricted by participant membership.",
            "NASA-TLX and model utilization are exploratory workload proxies on 0-100 scales.",
        ]),
        "Model repetitions and participants are independent samples; the reported",
        "Mann-Whitney tests must not be interpreted as paired comparisons.",
        "",
        "COMPARISON METRICS",
        "-" * 78,
    ]
    for _, row in comparisons.iterrows():
        lines.extend([
            f"{row['domain']} — {row['metric']}",
            f"  MITLS: n={int(row['model_n'])}, mean={row['model_mean']:.4f}, SD={row['model_sd']:.4f}",
            f"  HITLS: n={int(row['hitls_n'])}, mean={row['hitls_mean']:.4f}, SD={row['hitls_sd']:.4f}",
            f"  NMAE={row['nmae']:+.2%}, Mann–Whitney p={row['mann_whitney_p']:.4g}",
            "",
        ])
    lines.extend([
        "",
        "TASK-BY-TASK TIMING",
        "-" * 78,
        ("HITLS task durations use intervals with two recorded onsets before or at the endpoint."
         if use_observed_scenario_end else
         "Partial HITLS recordings contribute tasks with a recorded following onset."),
        "HITLS n counts retained task occurrences. hitls_participants_n counts distinct participants.",
        "Detailed data: task_timing_comparison.csv",
        "Excluded observations: task_timing_outliers.csv",
        exclusion_label(
            exclude_outliers, excluded_by_metric["task_timing"]["MITLS"],
            excluded_by_metric["task_timing"]["HITLS"],
        ),
        "Figures: figures/task_timing/<procedure>_task_timing.png",
        "",
    ])
    for procedure in PROCEDURE_ORDER:
        procedure_rows = task_comparisons[task_comparisons["procedure"] == procedure]
        if procedure_rows.empty:
            continue
        lines.append(procedure)
        for _, row in procedure_rows.iterrows():
            model_text = (
                f"{row['model_mean']:.3f}s (n={int(row['model_n'])})"
                if int(row["model_n"]) else "N/A"
            )
            hitls_text = (
                f"{row['hitls_mean']:.3f}s (n={int(row['hitls_n'])})"
                if int(row["hitls_n"]) else "N/A"
            )
            comparison_text = (
                f", NMAE={row['nmae']:+.1%}, p={row['mann_whitney_p']:.4g}"
                if int(row["model_n"]) and int(row["hitls_n"]) else ""
            )
            lines.append(
                f"  {row['task_object']} / {row['task_value']}: "
                f"MITLS={model_text}, HITLS={hitls_text}{comparison_text}"
                f" | excluded MITLS={row['model_outliers_excluded']}, "
                f"HITLS={row['hitls_outliers_excluded']}"
            )
        lines.append("")
    lines.extend([
        "",
        "HIERARCHICAL AOI GAZE TIME",
        "-" * 78,
        "Levels: scenario (1), procedure (2), task (3)",
        "MITLS windows use a per-run offset from matching Cassandra and ACT-R production events.",
        "Runs without verified alignment are excluded from gaze comparisons.",
        "Clock evidence and exclusions: mitls_gaze_clock_alignment.csv",
        f"HITLS gap filter: no_intersection samples bracketed by the same AoI "
        f"less than {HITLS_AOI_BRIDGE_LIMIT_MS} ms apart are relabelled before analysis.",
        "The HITLS observations also include time shares from raw labels.",
        f"HITLS samples relabelled: {hitls_relabelled_samples}. "
        "Per-scenario counts are in validation_manifest.json.",
        "MITLS observations: aoi_hierarchy_mitls.csv",
        "HITLS observations: aoi_hierarchy_hitls.csv",
        "Comparison statistics: aoi_hierarchy_comparison.csv",
        "Excluded gaze-time observations: aoi_hierarchy_outliers.csv",
        exclusion_label(
            exclude_outliers, excluded_by_metric["aoi_gaze_time"]["MITLS"],
            excluded_by_metric["aoi_gaze_time"]["HITLS"],
        ),
        "Filtering is separate for each AoI, hierarchy window, and side.",
        "The resulting means can use different samples per AoI and need not sum to 100%.",
        "Scenario figure: figures/aoi_hierarchy/scenario_aoi.png",
        "HITLS participant figure: figures/aoi_hierarchy/hitls_aoi_by_participant.png",
        "The participant figure shows observed gaze profiles before statistical filtering.",
        ("HITLS recordings with a last-task endpoint contribute to scenario gaze only, where available."
         if use_observed_scenario_end else
         "Partial HITLS recordings contribute only their recorded task intervals."),
        "Procedure figures: figures/aoi_hierarchy/procedures/<procedure>_aoi.png",
        "Task figures: figures/aoi_hierarchy/tasks/<procedure>_task_aoi.png",
        f"Task gaze figures hide {len(hidden_aoi_tasks)} rows with median window duration "
        f"below {MIN_AOI_TASK_MEDIAN_S:g} s in both MITLS and HITLS.",
        "Task-window medians and display decisions: aoi_task_visibility.csv. The full comparison CSVs retain every task.",
        "",
    ])
    for observation_id, coverage in hitls_aoi_coverage.items():
        if coverage != "complete":
            lines.append(f"  HITLS gaze coverage: {observation_id}: {coverage}")
    for level in ("scenario", "procedure", "task"):
        level_rows = aoi_comparisons[aoi_comparisons["level"] == level]
        comparable = int(
            ((level_rows["model_n"] > 0) & (level_rows["hitls_n"] > 0)).sum()
        )
        lines.append(
            f"  Level { {'scenario': 1, 'procedure': 2, 'task': 3}[level] } "
            f"({level}): {len(level_rows)} AOI rows, {comparable} comparable"
            f" | {_aoi_exclusion_note(level_rows, exclude_outliers)}"
        )
    lines.append("")
    lines.extend([
        "",
        "TASK CROSSCHECK",
        "-" * 78,
        f"Gaze comparison: >= {MIN_FIXATION_S:.2f} s on an expected AoI in one fixation or model visual-target interval.",
        "MITLS target intervals end at the next visual attention shift or encoding.",
        "MITLS uses a recorded out-of-box target as the proxy for HITLS no_intersection.",
        "MITLS gaze misses require coverage of the full accepted task window.",
        "TARS/TARC use the natural task window. TARP-S/TARP-F extend short windows to 10 s.",
        "HITLS rates are averaged by participant and MITLS rates by replication.",
        "MITLS production rate uses explicit yes/no selections in the FSM task window.",
        "Tasks with absent or conflicting selections are omitted from the decision denominator.",
        "Task evidence: crosscheck_task_observations.csv",
        "Counts and rates: crosscheck_observation_summary.csv",
        *(["Combined figure: figures/crosscheck_comparison.png"] if crosscheck_comparisons else []),
        *[
            f"  {r['metric']}: MITLS {r['model_mean']:.2f}% (n={r['model_n']})"
            + (f"; HITLS {r['hitls_mean']:.2f}% (n={r['hitls_n']})" if r["hitls_n"] else "")
            for r in crosscheck_comparisons
        ],
        "",
        "HUMAN/MODEL ACTION LATENCY",
        "-" * 78,
        "Definition: first mapped command after task onset and before next task onset.",
        "MITLS action sources: Cognitive_Model and Aircraft mode transitions for manual autopilot engagement.",
        "Eligible human roles: performer and supporter.",
        "Editable mapping: model_validation/action_latency_mapping.json",
        "Mapping review: action_latency_mapping_summary.txt",
        "Observation audit: action_latency_observations.csv",
        "Interactive MITLS vs HITLS action timeline: timeline_compare.html",
        exclusion_label(
            exclude_outliers, excluded_by_metric["action_latency"]["MITLS"],
            excluded_by_metric["action_latency"]["HITLS"],
        ),
        "Mean-vs-mean comparison: action_latency_comparison.csv",
        "Unmapped task audit: action_latency_unmapped_tasks.csv",
        "Figures: figures/action_latency/<procedure>_action_latency.png",
        "",
    ])
    if action_comparisons.empty:
        lines.append("  No mapped action-latency observations were available.")
    else:
        for procedure in PROCEDURE_ORDER:
            procedure_rows = action_comparisons[
                action_comparisons["procedure"] == procedure
            ]
            if procedure_rows.empty:
                continue
            lines.append(procedure)
            for _, row in procedure_rows.iterrows():
                component = str(row.get("component", "") or "")
                component_text = f" — {component}" if component else ""
                model_text = (
                    f"{row['model_mean']:.3f}s (n={int(row['model_n'])})"
                    if int(row["model_n"]) else "N/A"
                )
                hitls_text = (
                    f"{row['hitls_mean']:.3f}s (n={int(row['hitls_n'])})"
                    if int(row["hitls_n"]) else "N/A"
                )
                lines.append(
                    f"  {row['task_object']} / {row['task_value']}{component_text} "
                    f"[{row['mapping_kind']}]: "
                    f"MITLS={model_text}, HITLS={hitls_text}; "
                    f"missing MITLS={int(row['model_missing'])}, "
                    f"HITLS={int(row['hitls_missing'])}"
                    f" | excluded MITLS={row['model_outliers_excluded']}, "
                    f"HITLS={row['hitls_outliers_excluded']}"
                )
            lines.append("")
    (output / "summary_report.txt").write_text("\n".join(lines), encoding="utf-8")
    return output
