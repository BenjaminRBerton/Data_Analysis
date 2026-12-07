"""Verify pilot-custom task allocations and compare only matched TARC flights."""

from __future__ import annotations

import csv
import json
import os
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pandas as pd

from model_validation.condition_validation import (
    HITLS, MITLS_OUTPUT, PROCEDURE_ORDER, _align_timing_events, _aligned_events, _current_state_events,
    _is_timing_endpoint, run_condition_validation,
)

RUN_NAME = re.compile(r"run_TARC-(\d+)_results_\d+_\d{4}(?:_\d{2}){5}")
ROLE_FIELDS = ("human_role", "autonomy_role")
TASK_FIELDS = ("procedure", "task_object", "value")
DELAY_FIELDS = ("delay_before_action", "delay_after_action")
EXPORT_DELAY_FIELDS = ("Time to Initiate Action", "Time after Ending Action")
DETAIL_FILES = (
    "mitls_timing_observations", "hitls_timing_observations", "aoi_hierarchy_mitls",
    "aoi_hierarchy_hitls", "task_timing_observations", "action_latency_observations",
    "crosscheck_observation_summary", "crosscheck_task_observations", "mitls_gaze_clock_alignment",
    "workload_observations",
)


def _normalize(value):
    return " ".join(str(value or "").casefold().split())


def _normalize_delay(value):
    text = "" if value is None else str(value).strip().casefold()
    try:
        return str(Decimal(text).normalize())
    except InvalidOperation:
        return text


def _allocation_paths():
    result = {}
    for folder in sorted(HITLS.glob("P[0-9][0-9]")):
        dedicated = folder / f"{folder.name}_TARC.csv"
        exports = sorted(folder.glob("briefing_export_*.csv"))
        if dedicated.is_file():
            result[folder.name] = dedicated
        elif len(exports) == 1:
            result[folder.name] = exports[0]
        elif len(exports) > 1:
            raise ValueError(f"Multiple allocation exports for {folder.name}; select their TARC CSV explicitly")
    return result


def _allocation(path):
    roles = defaultdict(set)
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            key = tuple(_normalize(row[name]) for name in ("Procedure", "Task Object", "Value"))
            role = tuple(_normalize(row[name]) for name in ("Human Role", "Autonomy Role"))
            if key[0] and key[1]:
                delay = tuple(_normalize_delay(row[name]) for name in EXPORT_DELAY_FIELDS) if role[1] == "performer" else ()
                roles[key].add((role, delay))
    return roles


def _audit_roles(events, expected):
    seen = defaultdict(set)
    for row in events:
        key = tuple(_normalize(row[field]) for field in TASK_FIELDS)
        role = tuple(_normalize(row[field]) for field in ROLE_FIELDS)
        if key[0] and key[1] and key[0] != "idle":
            delay = tuple(_normalize_delay(row.get(field)) for field in DELAY_FIELDS) if role[1] == "performer" else ()
            seen[key].add((role, delay))
    rows = []
    procedures = {_normalize(name) for name in PROCEDURE_ORDER}
    for key in sorted(expected.keys() | seen.keys()):
        allocation, observed = expected.get(key, set()), seen.get(key, set())
        if not observed:
            status = "not_observed"
        elif not allocation:
            status = "unmapped"
        elif len(allocation) != 1:
            status = "ambiguous_export"
        elif allocation == observed:
            status = "matched"
        elif {role for role, _ in allocation} == {role for role, _ in observed}:
            status = "delay_mismatch"
        else:
            status = "role_mismatch"
        encode = lambda pairs: "; ".join(" / ".join(pair) for pair in sorted(pairs))
        rows.append(dict(
            zip(TASK_FIELDS, key), expected_roles=encode({role for role, _ in allocation}),
            observed_roles=encode({role for role, _ in observed}), status=status,
            expected_delays=encode({delay for _, delay in allocation if delay}),
            observed_delays=encode({delay for _, delay in observed if delay}),
            flight_procedure=key[0] in procedures,
        ))
    return rows


def _counts(rows):
    matched = sum(row["status"] == "matched" for row in rows)
    rejected = sum(row["status"] in {"role_mismatch", "delay_mismatch", "ambiguous_export"} for row in rows)
    unmapped = sum(row["status"] == "unmapped" for row in rows)
    # Require observations from more than one flight procedure so a briefing
    # fragment or a single coincidentally matching state is insufficient.
    coverage = len({row["procedure"] for row in rows if row["flight_procedure"] and row["status"] == "matched"})
    return matched, rejected, unmapped, coverage


def _model_runs():
    archive = MITLS_OUTPUT / "old_output"
    result = defaultdict(list)
    for parent in [MITLS_OUTPUT, archive, *sorted(archive.glob("????_??_??"))]:
        for path in parent.glob("run_TARC-*_results_*"):
            match = RUN_NAME.fullmatch(path.name)
            if match and path.is_dir():
                result[int(match[1])].append(path)
    return result


def _pick_pilot_flight(pilot, expected):
    candidates, audit = [], []
    for path in sorted((HITLS / pilot / "scenarios").glob("*_TARC*_ingescape.csv")):
        if any(word in path.name.casefold() for word in ("training", "unfinished", "unifnished")):
            continue
        events = _current_state_events(path, include_allocation_delays=True)
        detail = _audit_roles(events, expected)
        audit.extend(dict(source="HITLS", file=path.name, **row) for row in detail)
        matched, rejected, _, coverage = _counts(detail)
        aligned = _align_timing_events(events, allow_partial=True)
        if matched and not rejected and coverage >= 2 and aligned:
            candidates.append((_is_timing_endpoint(aligned[-1]), "muted" not in path.name.casefold(), path.name))
    return max(candidates)[-1] if candidates else None, audit


def audit_allocations(output):
    allocations = _allocation_paths()
    runs = _model_runs()
    rows, task_rows, plans = [], [], []
    for index in sorted(set(runs) | set(range(1, len(allocations) + 1))):
        pilot = list(allocations)[index - 1] if 1 <= index <= len(allocations) else ""
        label = f"TARC-{index}"
        path = allocations.get(pilot)
        expected = _allocation(path) if path else {}
        approved = []
        seen_recordings = set()
        available = sorted(runs.get(index, []), key=lambda p: p.name[-19:], reverse=True)
        for run in available:
            base = dict(tarc=label, participant=pilot, model_run=run.name,
                        allocation_file=str(path.relative_to(HITLS)) if path else "")
            raw = run / "team-analyzer" / "cassandra_converted.csv"
            metadata = run / "run_metadata.json"
            if not (raw.is_file() and metadata.is_file()):
                rows.append(dict(base, status="missing_model_recording"))
                continue
            identity = json.loads(metadata.read_text(encoding="utf-8"))
            recording = identity.get("recording_id")
            events = _current_state_events(raw, include_allocation_delays=True)
            audit = _audit_roles(events, expected)
            task_rows.extend(dict(tarc=label, participant=pilot, source="MITLS", file=run.name, **row) for row in audit)
            matched, rejected, unmapped, coverage = _counts(audit)
            if not path:
                status = "no_allocation_mapping"
            elif identity.get("condition_name") != label:
                status = "metadata_condition_mismatch"
            elif rejected or coverage < 2:
                status = "allocation_unverified"
            elif recording and recording in seen_recordings:
                status = "duplicate_recording"
            else:
                status = "allocation_verified"
                approved.append(run)
                if recording:
                    seen_recordings.add(recording)
            rows.append(dict(base, status=status, matched_tasks=matched, mismatched_tasks=rejected,
                             matched_autonomy_delays=sum(bool(row["expected_delays"]) and row["status"] == "matched"
                                                         for row in audit),
                             unmapped_tasks=unmapped, verified_flight_procedures=coverage))
        if not available:
            rows.append(dict(tarc=label, participant=pilot, model_run="",
                             allocation_file=str(path.relative_to(HITLS)) if path else "", status="no_model_run"))
        if not approved:
            continue
        pilot_file, human_audit = _pick_pilot_flight(pilot, expected)
        task_rows.extend(dict(tarc=label, participant=pilot, **row) for row in human_audit)
        for row in rows:
            if row["tarc"] == label and row["status"] == "allocation_verified":
                row["hitls_scenario"] = pilot_file or ""
                row["status"] = "paired" if pilot_file else "allocation_verified_no_hitls_flight"
        if pilot_file:
            plans.append((label, pilot, approved, pilot_file))
    pd.DataFrame(rows).to_csv(output / "allocation_verification.csv", index=False)
    pd.DataFrame(task_rows).to_csv(output / "allocation_task_audit.csv", index=False)
    return plans


def _run_pair(plan, output_parent, exclude_outliers):
    label, pilot, runs, filename = plan
    print(f"\n=== {label} ({pilot}) ===", flush=True)
    flight = HITLS / pilot / "scenarios" / filename
    human = _aligned_events(flight, allow_partial=True)
    partial = human and not _is_timing_endpoint(human[-1])
    overrides = {
        run.name: _align_to_pilot_endpoint(
            human, _aligned_events(run / "team-analyzer" / "cassandra_converted.csv", allow_partial=True),
        ) for run in runs
    } if partial else {}
    human_bounds = {(pilot, filename): (human[0]["timestamp"], human[-1]["timestamp"])} if partial else {}
    return run_condition_validation(
        model_condition=None, model_runs=runs, hitls_condition="TARC",
        hitls_participants=[{"participant": pilot, "scenario_files": [filename]}],
        output_parent=output_parent, exclude_outliers=exclude_outliers, export_unit_observations=True,
        use_observed_scenario_end=True,
        model_alignment_overrides=overrides, hitls_crosscheck_bounds=human_bounds,
    )


def _align_to_pilot_endpoint(human, model):
    """End the model at the same task onset and occurrence within its flight."""
    def key(event):
        return tuple(_normalize(event[field]) for field in TASK_FIELDS)

    def onsets(events, target):
        previous = None
        for index, event in enumerate(events or []):
            current = key(event)
            if current == target and current != previous:
                yield index
            previous = current

    if not human or not model:
        return []
    target = key(human[-1])
    occurrence = len(list(onsets(human, target)))
    matches = list(onsets(model, target))
    if occurrence > len(matches) or matches[occurrence - 1] == 0:
        return []
    return model[:matches[occurrence - 1] + 1]


def build_tarc_details(output, *, exclude_outliers=False):
    output.mkdir(parents=True, exist_ok=True)
    plans = audit_allocations(output)
    if not plans:
        raise ValueError(f"No verified model–pilot TARC flights. Allocation audit: {output}")
    pair_details = {}
    with ProcessPoolExecutor(max_workers=min(3, len(plans))) as executor:
        jobs = {plan[0]: executor.submit(_run_pair, plan, output / "pairs", exclude_outliers)
                for plan in plans}
        for label, future in jobs.items():
            pair_details[label] = future.result()
    return plans, pair_details


def combine_tarc_details(output, plans, pair_details):
    """Collect ordinary observation exports and retain manifest-level pair identity."""
    merged = output / "TARC"
    merged.mkdir(exist_ok=True)
    for stem in DETAIL_FILES:
        frames = []
        for path in pair_details.values():
            try:
                frames.append(pd.read_csv(path / f"{stem}.csv", keep_default_na=False))
            except pd.errors.EmptyDataError:
                continue
        combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        combined.to_csv(merged / f"{stem}.csv", index=False)
    manifests = [json.loads((path / "validation_manifest.json").read_text()) for path in pair_details.values()]
    payload = {
        "model_aggregate": None, "model_source_runs": [run.name for _, _, runs, _ in plans for run in runs],
        "model_omitted_source_runs": [], "hitls_participants": [pilot for _, pilot, _, _ in plans],
        "hitls_timing_last_recorded_count": sum(m["hitls_timing_last_recorded_count"] for m in manifests),
        "outlier_filtering": manifests[0]["outlier_filtering"],
        "model_pilot_pairs": {run.name: pilot for _, pilot, runs, _ in plans for run in runs},
    }
    (merged / "validation_manifest.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return merged


def _pair_index(output, tarc_run):
    details = json.loads((tarc_run / "pair_details.json").read_text())
    audit = pd.read_csv(tarc_run / "allocation_verification.csv", keep_default_na=False)
    lines = ["# Individual TARC validations", "",
             "| MITLS allocation | HITLS pilot | Model runs | Verified HITLS recording | Detail |",
             "|---|---|---:|---|---|"]
    for label, folder in details.items():
        subset = audit[audit["tarc"].eq(label) & audit["status"].eq("paired")]
        first = subset.iloc[0]
        location = os.path.relpath(tarc_run / folder, output)
        timing = "figures/timing_comparison.png"
        timing_link = f"[Timing]({location}/{timing}) · " if (tarc_run / folder / timing).is_file() else ""
        lines.append(f"| {label} | {first.participant} | {len(subset)} | `{first.hitls_scenario}` | "
                     f"[Report]({location}/summary_report.txt) · "
                     f"{timing_link}[Figures]({location}/figures) |")
    lines.extend(["", "See [paired metrics](tarc_paired_metrics.csv) for RMSE, MAPE, Pearson r, R², "
                  "and Spearman ρ for each available domain and pilot.", ""])
    (output / "tarc_pairs.md").write_text("\n".join(lines), encoding="utf-8")


def run_tarc_validation(*, exclude_outliers=False):
    from datetime import datetime

    from model_validation.condition_validation import VALIDATION_RUNS

    output = VALIDATION_RUNS / f"tarc_validation_{datetime.now():%Y_%m_%d_%H_%M_%S_%f}"
    plans, pair_details = build_tarc_details(output, exclude_outliers=exclude_outliers)
    combine_tarc_details(output, plans, pair_details)
    (output / "pair_details.json").write_text(
        json.dumps({label: str(path.relative_to(output)) for label, path in pair_details.items()}, indent=2) + "\n",
        encoding="utf-8",
    )
    summarize_tarc_validation(output)
    return output


def summarize_tarc_validation(output):
    from model_validation.three_condition_analysis import write_analysis

    _pair_index(output, output)
    write_analysis(output, {"TARC": output / "TARC"})


def _baseline_inputs(n_reps, exclude_outliers, supplied=None):
    from model_validation.condition_validation import VALIDATION_RUNS, _load_model_runs
    from model_validation.three_condition_validation import CONDITIONS, run_three_condition_validation

    required = {
        condition: [run.name for run in _load_model_runs(
            f"MBDT-{condition}", n_reps, latest_repetitions=True,
        )[2]]
        for condition in CONDITIONS
    } if supplied is None else {}
    candidates = [supplied] if supplied else sorted(VALIDATION_RUNS.glob("three_condition_*"), reverse=True)
    for path in candidates:
        manifest_path = path / "validation_manifest.json"
        if not manifest_path.is_file():
            continue
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest = saved.get("conditions", {})
        current_endpoints = saved.get("hitls_endpoint_policy", {}).get("procedure_timing", "").startswith(
            "Completed procedures",
        )
        matches = tuple(manifest) == CONDITIONS and all(
            len(item["selected_model_runs"]) == n_reps
            and (not required or item["selected_model_runs"] == required[condition])
            and item.get("detail_outlier_filtering") == exclude_outliers
            and (path / item["detail_directory"] / "validation_manifest.json").is_file()
            for condition, item in manifest.items()
        )
        if matches and (supplied is not None or current_endpoints):
            return path, {condition: path / item["detail_directory"] for condition, item in manifest.items()}
    if supplied:
        raise ValueError(f"{supplied} does not have the requested three-condition detail outputs")
    path = run_three_condition_validation(n_reps, exclude_outliers=exclude_outliers)
    manifest = json.loads((path / "validation_manifest.json").read_text())["conditions"]
    return path, {condition: path / item["detail_directory"] for condition, item in manifest.items()}


def run_four_condition_validation(n_reps=20, *, exclude_outliers=False, baseline_run=None, tarc_run=None):
    from datetime import datetime
    import shutil

    from model_validation.condition_validation import VALIDATION_RUNS
    from model_validation.three_condition_analysis import write_analysis

    baseline, details = _baseline_inputs(n_reps, exclude_outliers, baseline_run)
    if tarc_run is None:
        tarc_run = run_tarc_validation(exclude_outliers=exclude_outliers)
    if not (tarc_run / "TARC" / "validation_manifest.json").is_file():
        raise ValueError(f"No verified TARC detail exports in {tarc_run}")
    output = VALIDATION_RUNS / f"four_condition_{datetime.now():%Y_%m_%d_%H_%M_%S_%f}"
    output.mkdir(parents=True)
    details["TARC"] = tarc_run / "TARC"
    for name in ("allocation_verification.csv", "allocation_task_audit.csv"):
        shutil.copy2(tarc_run / name, output / name)
    _pair_index(output, tarc_run)
    (output / "source_validation_runs.json").write_text(
        json.dumps({"baseline_run": str(baseline.resolve()), "tarc_run": str(tarc_run.resolve())}, indent=2) + "\n",
        encoding="utf-8",
    )
    write_analysis(output, details)
    return output
