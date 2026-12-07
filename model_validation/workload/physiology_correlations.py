"""Correlate each QN-ACTR utilization channel with matched HITLS physiology."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from model_validation.workload.binned_cardiac_validation import KEYS as BIN_KEYS, _matched_changes, _procedure_bins
from model_validation.workload.physiology_figures import pearson_r, physiology_data
from model_validation.workload.physiology_validation import (
    TASK_KEYS, _collapse, _procedure_windows, _task_windows, _utilization_windows,
)

CHANNELS = {
    "utilization_pct": ("Overall_Utilization", "Overall"),
    "Perceptual_SubNetwork": ("Perceptual_SubNetwork", "Perceptual\nsubnetwork"),
    "Cognitive_SubNetwork": ("Cognitive_SubNetwork", "Cognitive\nsubnetwork"),
    "Motor_SubNetwork": ("Motor_SubNetwork", "Motor\nsubnetwork"),
    "Vision_Module": ("Vision_Module", "Vision"),
    "Audio_Module": ("Audio_Module", "Audio"),
    "Production_Module": ("Production_Module", "Production"),
    "Declarative_Module": ("Declarative_Module", "Declarative"),
    "Imaginary_Module": ("Imaginary_Module", "Imaginary"),
    "Motor_Module": ("Motor_Module", "Motor\nmodule"),
    "Speech_Module": ("Speech_Module", "Speech"),
}
PROCEDURE_KEYS = ["condition", "procedure"]
TASK_MEASURES = [
    ("task_pupil_comparison.csv", "pupil_change_mm", "Pupil diameter change"),
    ("task_blink_comparison.csv", "blink_rate_per_min", "Blink rate"),
    ("task_attention_comparison.csv", "hitls_aoi_switch_rate", "AoI switching rate"),
    ("task_attention_comparison.csv", "hitls_target_dwell_pct", "Target AoI dwell"),
    ("task_attention_comparison.csv", "hitls_fixation_rate", "Fixation rate"),
    ("task_attention_comparison.csv", "hitls_fixation_duration_ms", "Mean fixation duration"),
]
PROCEDURE_MEASURES = [
    ("procedure_heart_rate_comparison.csv", "heart_rate_change_bpm", "Heart-rate change · procedure 60 s"),
    ("procedure_hrv_comparison.csv", "rmssd_ms", "RMSSD · procedure 60 s"),
]
BIN_MEASURES = [
    ("binned_heart_rate_change_bpm_hitls_observations.csv", "heart_rate_change_bpm", "Heart-rate Δ · adjacent 30 s bins"),
    ("binned_rmssd_ms_30s_hitls_observations.csv", "rmssd_ms", "RMSSD Δ · adjacent 30 s bins*"),
]
LABELS = {metric: label for _, metric, label in [*TASK_MEASURES, *PROCEDURE_MEASURES]}
LABELS.update({f"{metric}_bin_change": label for _, metric, label in BIN_MEASURES})


def _model_windows(run, manifest):
    fields = {key: column for key, (column, _) in CHANNELS.items()}
    task_and_procedure, bins = [], []
    for condition, metadata in manifest.items():
        print(f"{condition}: reading module utilization", flush=True)
        detail = run / metadata["detail_directory"]
        windows = _task_windows(detail, "mitls")
        tasks = windows[windows["level"].eq("task")]
        procedures = _procedure_windows(windows)
        bin_windows = _procedure_bins(windows, 30).assign(level="bin")
        scheduled = pd.concat([tasks, procedures, bin_windows], ignore_index=True)
        for row, values in _utilization_windows(scheduled, metadata, fields):
            base = dict(condition=condition, procedure=row.procedure, unit_id=row.observation_id, **values)
            if row.level == "bin":
                bins.append(dict(base, observation_id=row.observation_id,
                                 bin_start_s=int(row.bin_start_s), bin_end_s=int(row.bin_end_s)))
            else:
                task_and_procedure.append(dict(base, level=row.level,
                                               task_object=row.task_object, task_value=row.task_value))
    model = pd.DataFrame(task_and_procedure)
    model[TASK_KEYS] = model[TASK_KEYS].fillna("")
    return model, pd.DataFrame(bins)


def _matched_levels(model, human, keys, metric):
    source = model[[*keys, "unit_id", *CHANNELS]]
    units = source.groupby([*keys, "unit_id"], as_index=False).mean(numeric_only=True)
    groups = units.groupby(keys)
    means = groups[list(CHANNELS)].mean()
    counts = groups[list(CHANNELS)].count()
    long = means.stack(future_stack=True).rename("mitls_value").to_frame()
    long["mitls_n"] = counts.stack(future_stack=True)
    long.index = long.index.set_names("channel", level=-1)
    paired = long.reset_index().merge(
        human[[*keys, f"{metric}_mean", f"{metric}_n"]], on=keys, validate="many_to_one",
    ).rename(columns={f"{metric}_mean": "hitls_value", f"{metric}_n": "hitls_n"})
    return paired.assign(physiology_metric=metric).dropna(subset=["mitls_value", "hitls_value"])


def _matched_bin_changes(model, human, metric):
    rows = []
    for channel in CHANNELS:
        present = model[[*BIN_KEYS, "unit_id", "observation_id", channel]].rename(
            columns={channel: "utilization_pct"},
        )
        paired = _matched_changes(present, human, metric).rename(columns={
            "utilization_pct_mean": "mitls_value", "utilization_pct_n": "mitls_n",
            f"{metric}_mean": "hitls_value", f"{metric}_n": "hitls_n",
        })
        rows.append(paired.assign(channel=channel, physiology_metric=f"{metric}_bin_change"))
    return pd.concat(rows, ignore_index=True).dropna(subset=["mitls_value", "hitls_value"])


def _statistics(pairs, conditions):
    rows = []
    for metric in LABELS:
        by_measure = pairs[pairs["physiology_metric"].eq(metric)]
        for channel in CHANNELS:
            sample = by_measure[by_measure["channel"].eq(channel)]
            for condition in [*conditions, "Pooled"]:
                group = sample if condition == "Pooled" else sample[sample["condition"].eq(condition)]
                x, y = "mitls_value", "hitls_value"
                r = pearson_r(group, x, y)
                rho = pearson_r(group[[x, y]].rank(method="average"), x, y)
                rows.append(dict(
                    physiology_metric=metric, physiology_label=LABELS[metric], channel=CHANNELS[channel][0],
                    channel_key=channel, condition=condition, matched_pairs=len(group),
                    pearson_r=r, r_squared=r**2, spearman_rho=rho,
                    median_mitls_n=group["mitls_n"].median(), median_hitls_n=group["hitls_n"].median(),
                ))
    return pd.DataFrame(rows)


def _plot(stats, output):
    pooled = stats[stats["condition"].eq("Pooled")]
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(22, 7), layout="constrained",
                             gridspec_kw={"wspace": 0.075})
    cmap = plt.get_cmap("RdBu_r").with_extremes(bad="#EBEDF0")
    counts = pooled.pivot(index="physiology_metric", columns="channel_key", values="matched_pairs").reindex(
        index=LABELS, columns=CHANNELS,
    ).to_numpy()
    for ax, field, title in zip(axes, ("pearson_r", "spearman_rho"), ("Pearson r", "Spearman ρ")):
        values = pooled.pivot(index="physiology_metric", columns="channel_key", values=field).reindex(
            index=LABELS, columns=CHANNELS,
        ).to_numpy()
        heatmap = ax.imshow(values, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
        for (row, col), value in np.ndenumerate(values):
            number = f"{value:+.2f}" if np.isfinite(value) else "—"
            ax.text(col, row, f"{number}\nn={counts[row, col]:.0f}", ha="center", va="center",
                    fontsize=8, color="white" if abs(value) >= 0.65 else "#20252B", linespacing=1.2)
        ax.set_xticks(range(len(CHANNELS)), [label for _, label in CHANNELS.values()], rotation=38, ha="right")
        ax.set_yticks(range(len(LABELS)), LABELS.values())
        ax.tick_params(length=0, labelsize=9)
        ax.set_title(title, fontweight="bold")
        ax.axhline(5.5, color="white", linewidth=2)
        ax.axhline(7.5, color="white", linewidth=2)
        ax.axvline(3.5, color="white", linewidth=2)
    fig.colorbar(heatmap, ax=axes, ticks=[-1, -0.5, 0, 0.5, 1], shrink=0.88, label="Correlation")
    conditions = ", ".join(stats.loc[stats["condition"].ne("Pooled"), "condition"].unique())
    fig.suptitle(f"QN-ACTR utilization and pilot physiology across {conditions}", fontsize=16)
    fig.supxlabel("n is the number of matched tasks, procedures, or adjacent-bin changes. "
                  "Gray cells have fewer than three pairs or a constant series.\n"
                  "* 30 s RMSSD is a sensitivity analysis. Adjacent-bin comparisons use the same contributors in both bins.",
                  fontsize=9)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def run_analysis(run):
    output = run / "physiology_exploration"
    data = physiology_data(output)
    conditions = json.loads((run / "validation_manifest.json").read_text(encoding="utf-8"))["conditions"]
    model, bins = _model_windows(run, conditions)
    tables = {}
    pairs = []
    for measures, level, keys in [
        (TASK_MEASURES, "task", TASK_KEYS), (PROCEDURE_MEASURES, "procedure", PROCEDURE_KEYS),
    ]:
        for filename, metric, _ in measures:
            if filename not in tables:
                table = pd.read_csv(data / filename)
                table[keys] = table[keys].fillna("")
                tables[filename] = table
            matched = _matched_levels(model[model["level"].eq(level)], tables[filename], keys, metric)
            pairs.append(matched.assign(window=level))
    for filename, metric, _ in BIN_MEASURES:
        paired = _matched_bin_changes(bins, pd.read_csv(data / filename), metric)
        pairs.append(paired.assign(window="adjacent_30s_bin_change"))
    paired = pd.concat(pairs, ignore_index=True)
    stats = _statistics(paired, list(conditions))
    stats.to_csv(data / "physiology_workload_correlations.csv", index=False)
    paired.to_csv(data / "physiology_workload_correlation_pairs.csv", index=False)
    _plot(stats, output / "physiology_workload_correlations.png")
    print(output / "physiology_workload_correlations.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Existing validation run with saved physiology comparison CSVs")
    run_analysis(parser.parse_args().run.resolve())
