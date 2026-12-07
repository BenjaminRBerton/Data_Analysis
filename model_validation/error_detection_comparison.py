"""Compare MITLS cue inspection with independently scored HITLS error outcomes."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from HITLS.performance.crosscheck_perf import MIN_FIXATION_S
from model_validation.crosscheck import _model_target_intervals
from model_validation.workload.physiology_validation import _model_recordings, _task_windows

ROOT = Path(__file__).resolve().parents[1]
HITLS = ROOT / "HITLS"
SOURCE_REPORT = HITLS / "compare_performance" / "error_report.txt"

# Exact targets from QN_ACTR_Model_Initialization_HAT.lisp. PFD retains the
# established model AoI definition to match the existing altitude comparison.
EXACT_TARGETS = {(2130, 1280): "FLAPS", (1690, 1010): "FLAPS_POS", (760, 450): "WIND-SOCK"}
CUES = {
    "alt": ("Altitude", "LINE-UP AND HOLD", "Select Altitude", {"PFD"}, "PFD · Select Altitude"),
    "flaps": ("Flaps", "BEFORE TAKEOFF", None, {"FLAPS", "FLAPS_POS"}, "Lever or indication · Before Takeoff"),
    "winds": ("Winds", "LINE-UP AND HOLD", "Winds", {"WIND-SOCK"}, "Windsock · Winds Check"),
}
MEASURES = {
    "mitls_inspection": ("MITLS cue inspection", "#2C638C"),
    "hitls_crosscheck": ("HITLS crosscheck", "#528478"),
    "hitls_outcome": ("HITLS correction or detection", "#AB492D"),
}
HUMAN_CUES = {"alt": "PFD · Select Altitude", "flaps": "ND · Takeoff Clearance", "winds": "Manually coded"}
HUMAN_OUTCOMES = {"alt": "5,000 ft at Airspeed’s alive", "flaps": "Takeoff flaps at Airspeed’s alive",
                  "winds": "Manual detection code"}
HUMAN_FIELDS = {"alt": "alt_corrected", "flaps": "flaps_corrected", "winds": "winds_detected"}
FIGURE = "error_detection_comparison.png"
SUMMARY = "error_detection_comparison.csv"
OBSERVATIONS = "error_detection_observations.csv"
HEADING = "## Error scenarios and model cue inspection"


def _inspection(windows, intervals, coverage, targets):
    """Score an observed target bout, using complete coverage for misses."""
    if windows.empty or coverage is None:
        return None, None, None, None
    # Before Takeoff is treated as a full procedure span. The other windows
    # select the relevant task, including its ending boundary.
    start = windows["window_start_s"].min()
    end = windows["window_end_s"].max()
    dwell = max((min(right, end) - max(left, start)
                 for left, right, label in intervals if label in targets and right > start and left < end),
                default=0.0)
    if dwell >= MIN_FIXATION_S - 1e-9:
        observed = True
    elif coverage[0] <= start and coverage[1] >= end:
        observed = False
    else:
        observed = None
    return observed, start, end, dwell


def _model_observations(details, manifest):
    rows = []
    for condition, detail in details.items():
        model = _task_windows(detail, "mitls")
        metadata = manifest["conditions"][condition]
        for path, windows in _model_recordings(model, metadata):
            if not all((path / folder / filename).is_file() for folder, filename in [
                ("trace_analyzer", "trace.txt"), ("eye_movement", "results_eye_movement.txt"),
            ]):
                continue
            intervals, coverage = _model_target_intervals(path, target_labels=EXACT_TARGETS)
            for error, (_, procedure, task, targets, _) in CUES.items():
                selected = windows[windows["procedure"].eq(procedure)]
                if task is None:
                    selected = selected[selected["level"].eq("procedure")]
                else:
                    selected = selected[selected["level"].eq("task") & selected["task_object"].eq(task)]
                hit, start, end, dwell = _inspection(selected, intervals, coverage, targets)
                rows.append(dict(condition=condition, error_type=error, unit_id=path.name,
                                 measure="mitls_inspection", observed=hit, window_start_s=start,
                                 window_end_s=end, max_target_dwell_s=dwell))
    return rows


def _human_observations(conditions):
    text = SOURCE_REPORT.read_text(encoding="utf-8")
    report, _ = json.JSONDecoder().raw_decode(text.split("\n", 1)[1])
    for pilot, scenarios in report["per_participant"].items():
        personal = HITLS / pilot / "cleaned" / f"{pilot}_error_perf_report.txt"
        personal_rows = {}
        if personal.is_file():
            source, _ = json.JSONDecoder().raw_decode(personal.read_text(encoding="utf-8"))
            personal_rows = {row["file"]: row for row in source["scenarios"]}
        for scenario in scenarios:
            condition, error = scenario["condition"], scenario["error_type"]
            if condition not in conditions or error not in CUES:
                continue
            base = dict(condition=condition, error_type=error, unit_id=pilot, scenario=scenario["scenario"])
            yield dict(base, measure="hitls_crosscheck", observed=scenario["crosschecked"])
            outcome = scenario["corrected"]
            if outcome is None:
                # A missing gaze score does not erase an independently scored outcome.
                outcome = personal_rows.get(scenario["scenario"], {}).get(HUMAN_FIELDS[error])
            yield dict(base, measure="hitls_outcome", observed=outcome)


def _summarize(observations, conditions):
    rows = []
    for condition in conditions:
        for error in CUES:
            for measure in MEASURES:
                observed = observations.loc[observations["condition"].eq(condition)
                                            & observations["error_type"].eq(error)
                                            & observations["measure"].eq(measure), "observed"]
                n = observed.notna().sum()
                count = observed.eq(True).sum()
                rows.append(dict(condition=condition, error_type=error, measure=measure,
                                 count=count, assessable=n, rate=count / n if n else np.nan))
    return pd.DataFrame(rows)


def _plot(summary, conditions, output):
    fig, axes = plt.subplots(len(CUES), len(MEASURES), figsize=(13, 8), sharex=True, squeeze=False,
                             layout="constrained")
    positions = np.arange(len(conditions))
    lookup = summary.set_index(["error_type", "measure", "condition"]).sort_index()
    for row, (error, (label, _, _, _, model_cue)) in enumerate(CUES.items()):
        for col, (measure, (heading, color)) in enumerate(MEASURES.items()):
            ax = axes[row, col]
            subset = lookup.loc[(error, measure)].reindex(conditions)
            if row == 0:
                ax.set_title(heading, loc="left", fontsize=12, fontweight="bold", pad=24)
            cue = (model_cue if col == 0 else
                   HUMAN_CUES[error] if col == 1 else HUMAN_OUTCOMES[error])
            ax.text(0, 1.015, cue, transform=ax.transAxes, fontsize=10)
            ax.barh(positions, subset["rate"], height=0.49, color=color, zorder=2)
            for y, item in enumerate(subset.itertuples()):
                if item.assessable:
                    text = f"{item.count}/{item.assessable} ({item.rate:.0%})"
                    x = item.rate
                else:
                    text, x = "Unavailable", 0.0
                ax.annotate(text, (x, y), xytext=(5, 0), textcoords="offset points",
                            va="center", fontsize=9)
            ax.set_yticks(positions, conditions if col == 0 else [""] * len(conditions))
            ax.set(xlim=(0, 1.35), ylim=(len(conditions) - 0.5, -0.5),
                   xticks=[0, 0.25, 0.5, 0.75, 1])
            ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
            ax.tick_params(axis="y", length=0)
            ax.tick_params(axis="x", labelbottom=row == len(CUES) - 1)
            ax.grid(axis="x", color="#E1E7EC", zorder=1)
            ax.spines[["top", "right", "left"]].set_visible(False)
            if col == 0:
                ax.set_ylabel(label, fontweight="bold")
    fig.suptitle("MITLS cue inspection alongside HITLS error outcomes", fontsize=16, fontweight="bold")
    fig.supxlabel("MITLS inspection requires a 0.5 s visual-target bout. Model detection of an injected error was not measured.\n"
                  "HITLS gaze uses the saved error-report criterion. Correction and detection denominators use available outcomes.",
                  fontsize=9)
    fig.savefig(output, dpi=175)
    plt.close(fig)


def write_error_detection_comparison(output, details, manifest):
    if not SOURCE_REPORT.is_file():
        return
    conditions = list(manifest["conditions"])
    observations = pd.DataFrame([*_model_observations(details, manifest), *_human_observations(conditions)])
    summary = _summarize(observations, conditions)
    observations.to_csv(output / OBSERVATIONS, index=False)
    summary.to_csv(output / SUMMARY, index=False)
    (output / "figures").mkdir(exist_ok=True)
    _plot(summary, conditions, output / "figures" / FIGURE)


def error_report_section(output):
    if not (output / "figures" / FIGURE).is_file() or not (output / SUMMARY).is_file():
        return []
    summary = pd.read_csv(output / SUMMARY)
    flaps = summary[summary["error_type"].eq("flaps") & summary["measure"].eq("mitls_inspection")]
    flap_counts = " · ".join(f"{row.condition} {row.count}/{row.assessable}"
                             for row in flaps.itertuples() if row.assessable)
    return [
        "", HEADING, "",
        f"![MITLS cue inspection and HITLS error outcomes](figures/{FIGURE})", "",
        "MITLS values describe inspection of a visual cue in the selected model runs. "
        "The runs lack verified exposure to the corresponding injected errors, so MITLS detection rates are unavailable.",
        "",
        "For flaps, MITLS uses the exact flap lever or flap-position indication across **Before Takeoff**. "
        f"Assessable MITLS inspection counts are {flap_counts or 'unavailable'}. "
        "The saved HITLS analysis uses any ND hit during **Takeoff Clearance**. Its gaze labels do not "
        "identify the flap lever or indicator separately. MITLS winds inspection uses the windsock. "
        "HITLS wind crosscheck and detection are manually coded.", "",
        "HITLS correction uses available aircraft-state evidence at Airspeed’s alive. "
        "The TARP-F flaps correction count includes one recording with valid aircraft-state evidence "
        "and an unavailable gaze score. See [the HITLS error report](../../../HITLS/compare_performance/error_report.txt) "
        "for the original joint-outcome analysis.", "",
        f"[Rates and assessable counts]({SUMMARY}) · [Run and pilot observations]({OBSERVATIONS})", "",
    ]
