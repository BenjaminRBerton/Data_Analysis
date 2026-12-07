"""Task-onset to human/model command latency analysis.

HITLS commands are matched against pilot/interface events such as
``PanelListener`` and ``Shared Interface``. MITLS uses ``Cognitive_Model``
commands, with an Aircraft mode-transition proxy for manual autopilot engagement.
TARS Agent automation commands are never treated as modelled human actions.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from model_validation.outliers import (
    METHOD, OUTLIER_LABEL, OUTLIER_POINT, RULE_DESCRIPTION, excluded_counts_label, outlier_mask,
)


HERE = Path(__file__).resolve().parent
DEFAULT_MAPPING = HERE / "action_latency_mapping.json"
ELIGIBLE_HUMAN_ROLES = {"performer", "supporter"}
CONTROL_ANTICIPATION_S = 10.0
POST_TRANSITION_GRACE_S = 0.25

def _norm(value: object) -> str:
    return str(value or "").strip().casefold()


def _values_equal(actual: str, expected: str) -> bool:
    actual_norm, expected_norm = _norm(actual), _norm(expected)
    try:
        return abs(float(actual_norm) - float(expected_norm)) <= 1e-6
    except ValueError:
        return actual_norm == expected_norm


def load_mapping(path: Path = DEFAULT_MAPPING) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rules = payload.get("rules", [])
    seen = set()
    for rule in rules:
        rule_id = rule["id"]
        if rule_id in seen:
            raise ValueError(f"Duplicate action-latency mapping id: {rule_id}")
        seen.add(rule_id)
        for event in rule.get("model_events", []):
            manual_autopilot_proxy = (
                rule_id == "engine_failure_autopilot_approve"
                and event.get("agent") == "Aircraft"
                and event.get("source") == "flight_director"
                and event.get("values") == ["2"]
                and event.get("requires_value_change")
                and event.get("human_role") == "performer"
            )
            if event.get("agent") != "Cognitive_Model" and not manual_autopilot_proxy:
                raise ValueError(
                    f"{rule_id}: MITLS model events must use Cognitive_Model "
                    "or the manual autopilot Aircraft transition"
                )
    return rules


def _rule_key(procedure: str, task_object: str, task_value: str) -> tuple[str, str, str]:
    return (_norm(procedure), _norm(task_object), _norm(task_value))


def _stream_rows(path: Path, change_sources: set[tuple[str, str]]) -> list[dict]:
    rows = []
    previous_values: dict[tuple[str, str], str] = {}
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream, delimiter=";")
        fields = set(reader.fieldnames or [])
        if "timestamp" in fields:
            time_field, time_scale = "timestamp", 1.0
        elif "relative_time_us" in fields:
            time_field, time_scale = "relative_time_us", 1_000_000.0
        else:
            return rows
        for row in reader:
            try:
                timestamp = float(row[time_field]) / time_scale
            except (KeyError, TypeError, ValueError):
                continue
            event = {
                "timestamp": timestamp,
                "agent": row.get("agent", ""),
                "source": row.get("source", ""),
                "value": row.get("value", ""),
            }
            key = (event["agent"], event["source"])
            if key in change_sources:
                previous = previous_values.get(key)
                value = event["value"]
                event["value_changed"] = previous is not None and not _values_equal(value, previous)
                previous_values[key] = value
            rows.append(event)
    return rows


def _event_matches(row: dict, specification: dict) -> bool:
    if row["agent"] != specification.get("agent"):
        return False
    if row["source"] != specification.get("source"):
        return False
    if specification.get("requires_value_change") and not row.get("value_changed"):
        return False
    prefixes = specification.get("value_prefixes")
    if prefixes and not _norm(row["value"]).startswith(tuple(_norm(prefix) for prefix in prefixes)):
        return False
    expected_values = specification.get("values")
    if expected_values is None:
        return True
    return any(_values_equal(row["value"], expected) for expected in expected_values)


def _first_action(
    rows: list[dict], event_windows: list[tuple[dict, float, float]],
) -> tuple[dict | None, int]:
    if not event_windows:
        return None, 0
    start_s = min(start for _, start, _ in event_windows)
    end_s = max(end for _, _, end in event_windows)
    candidates = [
        row for row in rows
        if start_s <= row["timestamp"] < end_s
        and any(
            start <= row["timestamp"] < end and _event_matches(row, specification)
            for specification, start, end in event_windows
        )
    ]
    return (min(candidates, key=lambda row: row["timestamp"]), len(candidates)) if candidates else (None, 0)


def _scenario_observations(
    path: Path,
    side: str,
    observation_id: str,
    participant: str,
    rules_by_key: dict[tuple[str, str, str], list[dict]],
    *,
    timeline_tasks: list[dict] | None = None,
    aligned_events: list[dict] | None = None,
    bound_to_endpoint: bool = False,
) -> tuple[list[dict], list[dict]]:
    # Local import avoids a module-import cycle while sharing the exact timing
    # alignment (including aborted-fragment handling) with condition validation.
    from model_validation.condition_validation import _aligned_events, _is_timing_endpoint

    is_hitls = side == "HITLS"
    exists = path.is_file()
    states = aligned_events
    if states is None and exists:
        states = _aligned_events(path, allow_partial=is_hitls)
    if not is_hitls and (not states or len(states) < 2):
        return [], []
    if states:
        coverage = "complete" if _is_timing_endpoint(states[-1]) else "partial"
    else:
        coverage = "unalignable" if exists else "recording_unavailable"
    event_field = "human_events" if is_hitls else "model_events"
    change_sources = {
        (event["agent"], event["source"])
        for rules in rules_by_key.values()
        for rule in rules
        for event in rule.get(event_field, [])
        if event.get("requires_value_change")
    }
    rows = _stream_rows(path, change_sources) if states else []
    endpoint_s = states[-1]["timestamp"] if states and bound_to_endpoint else None
    if endpoint_s is not None:
        rows = [row for row in rows if states[0]["timestamp"] <= row["timestamp"] < endpoint_s]
    partial_end_s = (
        max(row["timestamp"] for row in rows)
        if coverage == "partial" and rows else None
    )
    observations, unmapped = [], []
    observed_rule_ids, ineligible_rule_ids = set(), set()
    recording = {
        "side": side,
        "observation_id": observation_id,
        "participant": participant,
        "recording_coverage": coverage,
    }

    for task_order, state in enumerate(states or []):
        if endpoint_s is not None and state["timestamp"] >= endpoint_s:
            break
        following = states[task_order + 1] if task_order + 1 < len(states) else None
        nominal_end_s = following["timestamp"] if following is not None else (
            partial_end_s if partial_end_s is not None else state["timestamp"]
        )
        human_role = _norm(state.get("human_role"))
        key = _rule_key(state["procedure"], state["task_object"], state["value"])
        matched_rules = rules_by_key.get(key, [])
        common = {
            **recording,
            "procedure": state["procedure"],
            "task_object": state["task_object"],
            "task_value": state["value"],
            "task_order": task_order,
            "human_role": state.get("human_role", ""),
            "autonomy_role": state.get("autonomy_role", ""),
            "interaction": state.get("interaction", ""),
            "task_onset_s": state["timestamp"],
            "window_end_s": nominal_end_s,
        }
        if timeline_tasks is not None:
            timeline_tasks.append(common)
        # Some scenario tasks leave human_role unspecified even though the
        # recordings contain a pilot/model action (for example PAX SAFETY).
        # Only exclude a task when it has an explicit, ineligible human role.
        if human_role and human_role not in ELIGIBLE_HUMAN_ROLES:
            ineligible_rule_ids.update(rule["id"] for rule in matched_rules)
            continue
        if not matched_rules:
            unmapped.append(common)
            continue
        # Multiple rules for one task are intentional component mappings (for
        # example left and right anti-ice switches). Measure each independently.
        for rule in matched_rules:
            observed_rule_ids.add(rule["id"])
            # Pilots may configure a distinctive control before TARS advances
            # to that task. Preserve the official onset as the latency origin,
            # but admit a bounded look-back so anticipation is represented by
            # a negative latency. A short grace after the following transition
            # absorbs cross-agent timestamp ordering at task boundaries.
            is_control = str(rule.get("kind", "")).startswith("control")
            has_direct_human_output = any(
                event.get("agent") != "Aircraft"
                for event in rule.get("human_events", [])
            )
            configured_anticipation_s = rule.get("anticipation_window_s")
            if configured_anticipation_s is not None:
                anticipation_s = float(configured_anticipation_s)
            elif side == "HITLS" and is_control and has_direct_human_output:
                anticipation_s = CONTROL_ANTICIPATION_S
            else:
                anticipation_s = 0.0
            completion_end = state["timestamp"] + float(rule.get("completion_window_s", 0.0))
            event_windows = [
                (
                    spec,
                    state["timestamp"] - float(spec.get("anticipation_window_s", anticipation_s)),
                    max(completion_end, nominal_end_s + float(spec.get(
                        "post_transition_grace_s", POST_TRANSITION_GRACE_S,
                    ))),
                )
                for spec in rule.get(event_field, [])
                if all(
                    field not in spec or _norm(spec[field]) == _norm(state.get(field))
                    for field in ("interaction", "human_role")
                )
            ]
            if endpoint_s is not None:
                event_windows = [(spec, max(start, states[0]["timestamp"]), min(end, endpoint_s))
                                 for spec, start, end in event_windows]
            matching_start_s = min(
                (start for _, start, _ in event_windows),
                default=state["timestamp"] - anticipation_s,
            )
            matching_end_s = max(
                (end for _, _, end in event_windows),
                default=max(nominal_end_s + POST_TRANSITION_GRACE_S, completion_end),
            )
            action, candidate_count = _first_action(rows, event_windows)
            observations.append({
                **common,
                "matching_window_start_s": matching_start_s,
                "matching_window_end_s": matching_end_s,
                "mapping_id": rule["id"],
                "mapping_kind": rule.get("kind", ""),
                "component": rule.get("component", ""),
                "status": "matched" if action else "missing_action",
                "action_timestamp_s": action["timestamp"] if action else np.nan,
                "latency_s": action["timestamp"] - state["timestamp"] if action else np.nan,
                "matched_agent": action["agent"] if action else "",
                "matched_source": action["source"] if action else "",
                "matched_value": action["value"] if action else "",
                "candidate_count": candidate_count,
            })
    if is_hitls:
        for rules in rules_by_key.values():
            for rule in rules:
                if rule["id"] in observed_rule_ids:
                    continue
                if not states:
                    status = coverage
                elif rule["id"] in ineligible_rule_ids:
                    status = "ineligible_role"
                else:
                    status = "task_not_present"
                observations.append({
                    **recording,
                    "procedure": rule["procedure"],
                    "task_object": rule["task_object"],
                    "task_value": rule["task_value"],
                    "mapping_id": rule["id"],
                    "mapping_kind": rule.get("kind", ""),
                    "component": rule.get("component", ""),
                    "status": status,
                })
    return observations, unmapped


def _describe(values: pd.Series) -> dict:
    clean = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    return {
        "n": int(clean.size),
        "mean": float(clean.mean()) if clean.size else np.nan,
        "sd": float(clean.std(ddof=1)) if clean.size > 1 else 0.0,
        "median": float(np.median(clean)) if clean.size else np.nan,
        "values": clean,
    }


def _comparison_frame(observations: pd.DataFrame) -> pd.DataFrame:
    if observations.empty:
        return pd.DataFrame()
    observations = observations[observations["status"].isin(["matched", "missing_action"])]
    rows = []
    key_columns = [
        "mapping_id", "mapping_kind", "component", "procedure", "task_object", "task_value"
    ]
    for key, group in observations.groupby(key_columns, dropna=False, sort=False):
        model_all = group[group["side"] == "MITLS"]
        human_all = group[group["side"] == "HITLS"]
        model = _describe(model_all.loc[
            (model_all["status"] == "matched") & ~model_all["excluded_outlier"], "latency_s"
        ])
        human = _describe(human_all.loc[
            (human_all["status"] == "matched") & ~human_all["excluded_outlier"], "latency_s"
        ])
        nmae = (
            (model["mean"] - human["mean"]) / human["mean"]
            if np.isfinite(human["mean"]) and human["mean"] != 0 and np.isfinite(model["mean"])
            else np.nan
        )
        p_value = np.nan
        if model["n"] and human["n"]:
            p_value = float(mannwhitneyu(
                model["values"], human["values"], alternative="two-sided"
            ).pvalue)
        rows.append({
            "mapping_id": key[0],
            "mapping_kind": key[1],
            "component": key[2],
            "procedure": key[3],
            "task_object": key[4],
            "task_value": key[5],
            "model_n": model["n"],
            "model_outliers_excluded": int(model_all["excluded_outlier"].sum()),
            "model_mean": model["mean"],
            "model_sd": model["sd"],
            "model_median": model["median"],
            "model_missing": int((model_all["status"] != "matched").sum()),
            "hitls_n": human["n"],
            "hitls_outliers_excluded": int(human_all["excluded_outlier"].sum()),
            "hitls_mean": human["mean"],
            "hitls_sd": human["sd"],
            "hitls_median": human["median"],
            "hitls_missing": int((human_all["status"] != "matched").sum()),
            "nmae": nmae,
            "mann_whitney_p": p_value,
        })
    return pd.DataFrame(rows)


def analyze_action_latency(
    runs: list[Path], participants: list[dict], hitls_root: Path,
    mapping_path: Path = DEFAULT_MAPPING,
    *, exclude_outliers: bool = True, timeline_tasks: list[dict] | None = None,
    model_alignment_overrides: dict[str, list[dict]] | None = None,
    hitls_partial_scenarios: set[tuple[str, str]] = frozenset(),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return action audit frames and optionally collect all aligned task onsets."""
    from model_validation.condition_validation import _hitls_recording_path

    rules = load_mapping(mapping_path)
    rules_by_key: dict[tuple[str, str, str], list[dict]] = {}
    for rule in rules:
        key = _rule_key(rule["procedure"], rule["task_object"], rule["task_value"])
        rules_by_key.setdefault(key, []).append(rule)

    observations, unmapped = [], []
    for run in runs:
        path = run / "team-analyzer" / "cassandra_converted.csv"
        if path.is_file():
            override = (model_alignment_overrides or {}).get(run.name)
            found, missing_map = _scenario_observations(
                path, "MITLS", run.name, "", rules_by_key, timeline_tasks=timeline_tasks,
                aligned_events=override, bound_to_endpoint=override is not None,
            )
            observations.extend(found)
            unmapped.extend(missing_map)
    for item in participants:
        participant = item["participant"]
        for scenario_file in item["scenario_files"]:
            path = _hitls_recording_path(hitls_root, participant, scenario_file)
            found, missing_map = _scenario_observations(
                path,
                "HITLS",
                f"{participant}/{path.name}",
                participant,
                rules_by_key,
                timeline_tasks=timeline_tasks,
                bound_to_endpoint=(participant, scenario_file) in hitls_partial_scenarios,
            )
            observations.extend(found)
            unmapped.extend(missing_map)

    observation_frame = pd.DataFrame(observations)
    observation_frame["excluded_outlier"] = False
    if not observation_frame.empty:
        matched = observation_frame[observation_frame["status"] == "matched"]
        for _, group in matched.groupby(["side", "mapping_id"], sort=False):
            observation_frame.loc[group.index, "excluded_outlier"] = outlier_mask(
                group["latency_s"], exclude_outliers
            )
    unmapped_frame = pd.DataFrame(unmapped)
    return observation_frame, _comparison_frame(observation_frame), unmapped_frame


def _format_event_specification(event: dict) -> str:
    values = event.get("values")
    value_text = "ANY" if values is None else " | ".join(str(value) for value in values)
    if event.get("value_prefixes"):
        value_text = "starts with " + " | ".join(event["value_prefixes"])
    if event.get("requires_value_change"):
        value_text = "changed value" if values is None else f"changed to {value_text}"
    restrictions = [
        f"{field}: {event[field]}" for field in ("interaction", "human_role") if field in event
    ]
    if restrictions:
        value_text += f" ({', '.join(restrictions)})"
    if "anticipation_window_s" in event:
        value_text += f" (anticipation: {event['anticipation_window_s']:g}s)"
    if "post_transition_grace_s" in event:
        value_text += f" (post-transition grace: {event['post_transition_grace_s']:g}s)"
    return f"{event.get('agent', '')} / {event.get('source', '')} = {value_text}"


def format_action_mapping_summary(
    observations: pd.DataFrame,
    mapping_path: Path = DEFAULT_MAPPING,
    *,
    expected_model_runs: int | None = None,
    expected_hitls_scenarios: int | None = None,
    exclude_outliers: bool = True,
) -> str:
    """Render the configured and actually observed action mappings for review."""
    rules = load_mapping(mapping_path)
    coverage_text = ""
    if "recording_coverage" in observations:
        recordings = observations.loc[
            observations["side"] == "HITLS", ["observation_id", "recording_coverage"]
        ].drop_duplicates()
        counts = recordings["recording_coverage"].value_counts()
        coverage_text = (
            f"HITLS recording coverage: complete={counts.get('complete', 0)}, "
            f"partial={counts.get('partial', 0)}, "
            f"unavailable={counts.get('recording_unavailable', 0)}, "
            f"unalignable={counts.get('unalignable', 0)}"
        )
    lines = [
        "ACTION LATENCY MAPPING SUMMARY",
        "=" * 100,
        f"Mapping file: {mapping_path}",
        "Latency: task current_state onset -> first matching output in the bounded matching window",
        f"Outlier rule when enabled: {RULE_DESCRIPTION}",
        f"Outlier filtering: {'on' if exclude_outliers else 'off'}. "
        "Matched counts include flagged observations. Excluded matches are omitted from latency statistics.",
        (
            f"Default HITLS direct-control anticipation: up to {CONTROL_ANTICIPATION_S:g}s; "
            f"task-boundary grace: {POST_TRANSITION_GRACE_S:g}s; mapping overrides shown below"
        ),
        *([coverage_text] if coverage_text else []),
        "Partial HITLS recordings contribute the tasks within their recorded aligned interval.",
        "Missing action counts task occurrences with no matching output. Anticipated is a subset of matched.",
        "HITLS: configured pilot/interface agent outputs",
        "MITLS: Cognitive_Model outputs plus Aircraft mode transitions for manual autopilot engagement. "
        "TARS Agent is excluded.",
        (
            f"Input scope: MITLS runs={expected_model_runs if expected_model_runs is not None else 'unknown'}, "
            f"HITLS scenarios={expected_hitls_scenarios if expected_hitls_scenarios is not None else 'unknown'}"
        ),
        "Values shown as ANY accept any value, including an impulsion with an empty value.",
        "Rules labelled control_ambiguous are initial mappings requiring particular review.",
        "",
    ]
    for index, rule in enumerate(rules, start=1):
        mapping_id = rule["id"]
        lines.extend([
            f"{index:02d}. {rule['procedure']} — {rule['task_object']} / {rule['task_value']}",
            f"    Mapping ID: {mapping_id}",
            f"    Kind: {rule.get('kind', '')}",
            f"    Component: {rule.get('component', 'whole task')}",
            (
                "    Matching window override: "
                f"anticipation={rule.get('anticipation_window_s', 'default')}s, "
                f"completion={rule.get('completion_window_s', 'default')}s"
            ),
            "    Configured HITLS output(s):",
        ])
        for event in rule.get("human_events", []):
            lines.append(f"      - {_format_event_specification(event)}")
        lines.append("    Configured MITLS output(s):")
        for event in rule.get("model_events", []):
            lines.append(f"      - {_format_event_specification(event)}")

        if observations.empty or "mapping_id" not in observations:
            selected = pd.DataFrame()
        else:
            selected = observations[observations["mapping_id"] == mapping_id]
        for side in ("HITLS", "MITLS"):
            side_rows = selected[selected["side"] == side] if not selected.empty else selected
            matched = side_rows[side_rows["status"] == "matched"] if not side_rows.empty else side_rows
            missing = int((side_rows["status"] == "missing_action").sum()) if not side_rows.empty else 0
            anticipated = int((matched["latency_s"] < 0).sum()) if not matched.empty else 0
            excluded = int(matched["excluded_outlier"].sum()) if not matched.empty else 0
            actual = []
            if not matched.empty:
                actual = sorted({
                    f"{row['matched_agent']} / {row['matched_source']} = "
                    f"{row['matched_value'] if str(row['matched_value']) else '<impulsion>'}"
                    for _, row in matched.iterrows()
                })
            actual_text = "; ".join(actual) if actual else "none"
            lines.append(
                f"    Observed {side}: eligible={len(matched) + missing}, "
                f"matched={len(matched)}, anticipated={anticipated}, missing_action={missing}, "
                f"outliers_excluded={excluded}; "
                f"actual output(s): {actual_text}"
            )
            if side == "HITLS" and not side_rows.empty:
                for status, label in (
                    ("task_not_present", "Task not present"),
                    ("ineligible_role", "Task present with ineligible human role"),
                    ("recording_unavailable", "Recording unavailable"),
                    ("unalignable", "Recording could not be aligned"),
                ):
                    ids = sorted(set(side_rows.loc[side_rows["status"] == status, "participant"]))
                    if ids or status == "task_not_present":
                        lines.append(
                            f"    HITLS {label} ({len(ids)}): {', '.join(ids) or 'none'}"
                        )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def plot_action_latency(
    observations: pd.DataFrame, comparisons: pd.DataFrame, output_dir: Path,
    procedure_order: list[str], *, exclude_outliers: bool = True,
) -> None:
    """Plot distributions with condition means emphasized, one per procedure."""
    if comparisons.empty:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261123)
    for procedure in procedure_order:
        summary = comparisons[comparisons["procedure"] == procedure].copy()
        if summary.empty:
            continue
        summary = summary.reset_index(drop=True)
        y = np.arange(len(summary))
        row_height = 1.05 if exclude_outliers else 0.8
        fig_height = max(4.5, row_height * len(summary) + 1.8)
        fig, ax = plt.subplots(figsize=(11, fig_height))
        colours = {"MITLS": "#D65F5F", "HITLS": "#4878CF"}
        offsets = {"MITLS": -0.16, "HITLS": 0.16}
        has_outliers = False
        for side in ("MITLS", "HITLS"):
            mean_column = "model_mean" if side == "MITLS" else "hitls_mean"
            sd_column = "model_sd" if side == "MITLS" else "hitls_sd"
            means = summary[mean_column].to_numpy(dtype=float)
            sds = summary[sd_column].fillna(0.0).to_numpy(dtype=float)
            valid = np.isfinite(means)
            ax.errorbar(
                means[valid], y[valid] + offsets[side], xerr=sds[valid],
                fmt="D", ms=6, capsize=3, color=colours[side], label=f"{side} mean ± SD",
                zorder=4,
            )
            for index, mapping_id in enumerate(summary["mapping_id"]):
                matched = observations.loc[
                    (observations["mapping_id"] == mapping_id)
                    & (observations["side"] == side)
                    & (observations["status"] == "matched")
                ].dropna(subset=["latency_s"])
                center = y[index] + offsets[side]
                values = matched.loc[~matched["excluded_outlier"], "latency_s"].to_numpy(dtype=float)
                if len(values):
                    ax.scatter(
                        values, center + rng.normal(0, 0.035, len(values)),
                        s=13, alpha=0.28, color=colours[side], edgecolors="none", zorder=2,
                    )
                excluded = matched.loc[matched["excluded_outlier"], "latency_s"].to_numpy(dtype=float)
                if exclude_outliers and len(excluded):
                    ax.scatter(
                        excluded, center + rng.normal(0, 0.028, len(excluded)),
                        s=40, label=None if has_outliers else OUTLIER_LABEL, **OUTLIER_POINT,
                    )
                    has_outliers = True
        labels = []
        for _, row in summary.iterrows():
            component = str(row.get("component", "") or "")
            label = f"{row['task_object']}\n{row['task_value']}"
            if component:
                label += f"\n{component}"
            if exclude_outliers:
                label += "\n" + excluded_counts_label(
                    int(row["model_outliers_excluded"]), int(row["hitls_outliers_excluded"]),
                )
            labels.append(label)
        ax.set_yticks(y, labels, fontsize=8)
        ax.invert_yaxis()
        ax.axvline(0, color="#555555", linewidth=1.0, linestyle="--", alpha=0.65)
        ax.set_xlabel("Task onset → first mapped action (s; negative = anticipated)")
        ax.set_title(f"Human vs model action latency — {procedure}", fontweight="bold")
        fig.suptitle(
            f"{METHOD} filtering" if exclude_outliers else "Outlier filtering off",
            fontsize=9,
        )
        ax.grid(axis="x", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
        handles, labels_legend = ax.get_legend_handles_labels()
        unique = dict(zip(labels_legend, handles))
        ax.legend(unique.values(), unique.keys(), loc="lower right")
        fig.tight_layout()
        slug = re.sub(r"[^a-z0-9]+", "_", procedure.lower()).strip("_")
        fig.savefig(output_dir / f"{slug}_action_latency.png", dpi=160, bbox_inches="tight")
        plt.close(fig)
