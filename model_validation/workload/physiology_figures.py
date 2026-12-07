"""Labeled horizontal comparisons for physiology analysis figures."""

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from model_validation.condition_validation import PROCEDURE_ORDER

MODEL_COLOR = "#2C638C"
HUMAN_COLOR = "#AB492D"


@dataclass(frozen=True)
class BarColumn:
    value: str
    label: str
    color: str
    count: str | None = None
    signed: bool = False
    scale: str | None = None
    decimals: int = 2


def physiology_data(output: Path) -> Path:
    data = output / "data"
    data.mkdir(parents=True, exist_ok=True)
    return data


def pearson_r(paired, x, y):
    if len(paired) < 3 or min(paired[x].nunique(), paired[y].nunique()) < 2:
        return np.nan
    return paired[x].corr(paired[y])


def correlation_label(r, count, unit="pairs"):
    if not np.isfinite(r):
        return f"Pearson r and R² unavailable ({count} {unit})"
    return f"Pearson r = {r:+.3f}  ·  R² = {r**2:.1%}  ({count} {unit})"


def correlation_notes(frame, comparisons, groups, *, unit="pairs"):
    notes = {}
    for name in [*groups, "Pooled"]:
        sample = frame if name == "Pooled" else frame[frame["condition"].eq(name)]
        labels = []
        for label, x, y in comparisons:
            paired = sample.dropna(subset=[x, y])
            statistics = correlation_label(pearson_r(paired, x, y), len(paired), unit)
            labels.append(f"{label}  {statistics}" if label else statistics)
        notes[name] = "    |    ".join(labels)
    return notes


def _procedure_name(value):
    names = {"ENG FAILURE DURING TAKEOFF": "Engine Failure During Takeoff", "DECLARE PANPAN": "Declare PANPAN"}
    return names.get(value, value.title())


def _labeled_rows(frame):
    rows = frame.copy()
    if "task_object" in rows:
        rows = rows.sort_values("task_order", kind="stable")
        names = rows["task_object"].fillna("").astype(str)
        values = rows["task_value"].fillna("").astype(str)
        rows["label"] = names + (" · " + values).where(values.ne(""), "")
        repeated = rows.duplicated(["condition", "label"], keep=False)
        rows.loc[repeated, "label"] += " (" + rows.loc[repeated, "procedure"].map(_procedure_name) + ")"
    elif "procedure" in rows:
        rows["procedure_order"] = pd.Categorical(rows["procedure"], categories=PROCEDURE_ORDER, ordered=True)
        order = ["procedure_order"]
        rows["label"] = rows["procedure"].map(_procedure_name)
        if "bin_start_s" in rows:
            order.append("bin_start_s")
            rows["label"] += " · " + rows["bin_start_s"].astype(str) + "–" + rows["bin_end_s"].astype(str) + " s"
        rows = rows.sort_values(order, kind="stable")
    return rows


def paired_bars(frame, columns, output, title, *, groups=None, subtitle="", group_notes=None):
    """Plot aligned rows with exact values and a common scale across conditions."""
    frame = _labeled_rows(frame)
    if groups is None:
        groups = frame["condition"].drop_duplicates()
    sections = [(name, frame[frame["condition"].eq(name)]) for name in groups]
    sections = [(name, rows) for name, rows in sections if not rows.empty]
    if not sections:
        return
    small = len(frame) <= 26
    row_height = 0.40 if small else 0.22
    fig, axes = plt.subplots(
        len(sections), len(columns), squeeze=False, sharex="col",
        figsize=(max(12, len(columns) * 3.9 + 4.0), 1.15 + len(sections) * 0.55 + row_height * len(frame)),
        gridspec_kw={"height_ratios": [len(rows) for _, rows in sections]}, layout="constrained",
    )
    scales = {}
    for spec in columns:
        key = spec.scale or spec.value
        values = frame[spec.value].dropna()
        max_value = values.abs().max() if not values.empty else 0
        scales[key] = max(scales.get(key, 0), max_value)
    caption = "n is the number of runs or pilots contributing to the displayed mean."
    for index, ((name, rows), row_axes) in enumerate(zip(sections, axes)):
        y = np.arange(len(rows))
        note = (group_notes or {}).get(name)
        first = row_axes[0]
        first.set_title(f"{name}   ·   {note}" if note else name, loc="left", pad=23,
                        fontsize=11, fontweight="bold")
        for ax, col in zip(row_axes, columns):
            extent = (scales[col.scale or col.value] or 1) * (1.52 if col.signed else 1.30)
            ax.set(xlim=(-extent if col.signed else 0, extent), ylim=(len(rows) - 0.5, -0.5))
            ax.set_yticks(y, rows["label"] if ax is first else [""] * len(y),
                          fontsize=9 if small else 8)
            ax.tick_params(axis="y", length=0)
            ax.grid(axis="x", color="#E2E8EC", linewidth=0.8)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.axvline(0, color="#63717A", linewidth=0.8)
            values = rows[col.value].to_numpy(dtype=float)
            available = np.isfinite(values)
            ax.barh(y[available], values[available], height=0.50, color=col.color, zorder=2)
            counts = rows[col.count].to_numpy() if col.count else np.full(len(rows), np.nan)
            for pos, value, n in zip(y, values, counts):
                if not np.isfinite(value):
                    continue
                sign = "+" if col.signed else ""
                label = f"{value:{sign}.{col.decimals}f}"
                if np.isfinite(n):
                    label += f"  (n={n:.0f})"
                offset = 5 if value >= 0 else -5
                ax.annotate(label, (value, pos), xytext=(offset, 0), textcoords="offset points",
                            va="center", ha="left" if value >= 0 else "right", fontsize=8 if small else 7)
            ax.text(0.5, 1, col.label, transform=ax.transAxes, ha="center", va="bottom",
                    color=col.color, fontsize=9, fontweight="medium")
            ax.tick_params(axis="x", labelsize=8, labelbottom=index == len(sections) - 1)
    fig.suptitle(title, fontsize=15, fontweight="bold")
    text = [subtitle] if subtitle else []
    if any(col.count for col in columns):
        text.append(caption)
    if text:
        fig.supxlabel("\n".join(text), fontsize=9)
    fig.savefig(output, dpi=145)
    plt.close(fig)


def workload_bars(frame, value, label, output, title, *, groups=None, subtitle="", changes=None, centered=False):
    model, human = "utilization_pct_mean", f"{value}_mean"
    paired = frame.dropna(subset=[model, human])
    groups = list(paired["condition"].drop_duplicates() if groups is None else groups)
    sample = paired if changes is None else changes
    unit = "pairs" if changes is None else "matched changes"
    notes = correlation_notes(sample, [("", model, human)], groups, unit=unit)
    pooled = f"Pooled   ·   {notes['Pooled']}"
    subtitle = "\n".join(filter(None, (pooled, subtitle)))
    model_label = ("MITLS utilization from run median (pp)" if centered
                   else "MITLS QN-ACTR overall utilization (%)")
    paired_bars(paired, [
        BarColumn(model, model_label, MODEL_COLOR, "utilization_pct_n", signed=centered),
        BarColumn(human, label, HUMAN_COLOR, f"{value}_n", signed=value in {"pupil_change_mm", "heart_rate_change_bpm"}),
    ], output, title, groups=groups, subtitle=subtitle, group_notes=notes)
