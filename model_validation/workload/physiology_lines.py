"""Draw scenario-ordered physiology and workload lines from saved comparisons."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from model_validation.condition_validation import PROCEDURE_ORDER
from model_validation.workload.physiology_figures import (
    HUMAN_COLOR, MODEL_COLOR, correlation_label, pearson_r,
)

COMPARISONS = [
    ("task_blink_comparison", "task_workload_blink", "blink_rate_per_min", "Blink rate",
     "HITLS blinks/min", "Matched tasks in scenario order"),
    ("task_pupil_comparison", "task_workload_pupil", "pupil_change_mm", "Pupil diameter change",
     "HITLS pupil change (mm)", "Matched tasks in scenario order · SmartEye quality > 50%"),
    ("procedure_heart_rate_comparison", "procedure_workload_heart_rate", "heart_rate_change_bpm",
     "Heart-rate change", "HITLS heart-rate change (bpm)", "First eligible continuous 60-second procedure windows"),
    ("procedure_hrv_comparison", "procedure_workload_hrv", "rmssd_ms", "Heart-rate variability",
     "HITLS RMSSD (ms)", "First eligible continuous 60-second procedure windows"),
]

PROCEDURE_LABELS = {
    "BEFORE TAKEOFF": "Before\ntakeoff",
    "LINE-UP AND HOLD": "Line-up\nand hold",
    "TAKEOFF": "Takeoff",
    "ENG FAILURE DURING TAKEOFF": "Engine\nfailure",
    "ENGINE FIRE": "Engine\nfire",
    "DECLARE PANPAN": "Declare\nPANPAN",
    "AFTER TAKEOFF": "After\ntakeoff",
}


def _series_figure(frame, value, title, pilot_label, detail, conditions, output, *, centered=False):
    model = "utilization_change_pp_mean" if centered else "utilization_pct_mean"
    human = f"{value}_mean"
    n_model = "utilization_change_pp_n" if centered else "utilization_pct_n"
    paired = frame.dropna(subset=[model, human])
    task_level = "plot_task_number" in frame
    procedure_order = [name for name in PROCEDURE_ORDER if name in set(paired["procedure"])]
    fig, axes = plt.subplots(2, len(conditions), sharex="col", sharey="row", squeeze=False,
                             figsize=(13, 6.6), layout="constrained")
    model_label = "MITLS change from run median (pp)" if centered else "MITLS overall utilization (%)"
    for col, condition in enumerate(conditions):
        group = paired.loc[paired["condition"].eq(condition)]
        r = pearson_r(group, model, human)
        stats = correlation_label(r, len(group), "tasks" if task_level else "procedures")
        axes[0, col].set_title(f"{condition}\n{stats}", fontsize=10)
        if task_level:
            group = group.set_index("plot_task_number").sort_index()
            positions = np.arange(1, int(group.index.max()) + 1) if not group.empty else []
            group = group.reindex(positions)
        else:
            group = group.set_index("procedure").reindex(procedure_order)
            positions = np.arange(len(group))
            axes[1, col].set_xticks(positions, [PROCEDURE_LABELS[name] for name in procedure_order])
        for row, (series, count, label, color, signed) in enumerate([
            (model, n_model, model_label, MODEL_COLOR, centered),
            (human, f"{value}_n", pilot_label, HUMAN_COLOR,
             value in {"pupil_change_mm", "heart_rate_change_bpm"}),
        ]):
            ax = axes[row, col]
            ax.plot(positions, group[series], color=color, linewidth=1.45, zorder=2)
            dense = group[count].ge(5).to_numpy()
            x = np.asarray(positions)
            ax.scatter(x[dense], group.loc[dense, series], color=color, s=12, zorder=3)
            ax.scatter(x[~dense], group.loc[~dense, series], facecolors="white",
                       edgecolors=color, s=19, linewidth=0.9, zorder=3)
            if signed:
                ax.axhline(0, color="#87929A", linewidth=0.8, zorder=1)
            if col == 0:
                ax.set_ylabel(label, color=color)
            ax.tick_params(axis="both", labelsize=8)
            ax.tick_params(axis="y", colors=color)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#E2E8EC", linewidth=0.7)
        axes[1, col].set_xlabel("Matched task number" if task_level else "Procedure")
    pooled = correlation_label(pearson_r(paired, model, human), len(paired))
    fig.suptitle(f"{title} and model workload across the scenario", fontsize=15, fontweight="bold")
    fig.supxlabel(f"{detail}   ·   Open circles indicate fewer than five contributors\n"
                  f"Pooled · {pooled}", fontsize=9)
    fig.savefig(output, dpi=165)
    plt.close(fig)


def run_analysis(run):
    output = run / "physiology_exploration"
    data = output / "data"
    manifest = json.loads((run / "validation_manifest.json").read_text(encoding="utf-8"))
    conditions = list(manifest["conditions"])
    for table, stem, value, title, pilot_label, detail in COMPARISONS:
        frame = pd.read_csv(data / f"{table}.csv")
        _series_figure(frame, value, title, pilot_label, detail, conditions, output / f"{stem}_lines.png")
        centered_table = data / f"{table}_trend.csv"
        if centered_table.is_file():
            _series_figure(pd.read_csv(centered_table), value, title, pilot_label, detail, conditions,
                           output / f"{stem}_trend_lines.png", centered=True)
    print(f"Output: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Existing run with saved physiology comparison CSVs")
    run_analysis(parser.parse_args().run.resolve())
