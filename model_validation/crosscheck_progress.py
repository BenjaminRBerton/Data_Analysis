"""Plot task-level gaze crosscheck rates over the observed scenario window."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from model_validation.condition_validation import HITLS
from model_validation.shared.stats import pearson_r, spearman_r
from model_validation.three_condition_validation import CONDITIONS

BIN_EDGES = np.linspace(0, 100, 11)
# HITLS crosscheck reports round relative task onsets to milliseconds.
ONSET_TOLERANCE_S = 0.00051
COLORS = {"MITLS": "#A93639", "HITLS": "#315DAB"}


def _hitls_crosscheck_origin(path: Path) -> float:
    """Read the first timestamp used as the HITLS crosscheck clock origin."""
    if not path.is_file():
        return np.nan
    with path.open(encoding="utf-8-sig", errors="replace") as stream:
        header = next(stream, "").rstrip("\r\n").split(";", 2)
        scale = 1e-6 if len(header) > 1 and header[1] == "relative_time_us" else 1.0
        for line in stream:
            fields = line.split(";", 6)
            if len(fields) < 7:
                continue
            try:
                return float(fields[1]) * scale
            except ValueError:
                continue
    return np.nan


def _scenario_windows(detail: Path) -> pd.DataFrame:
    """Express each source's scenario gaze window in its crosscheck clock."""
    frames = []
    for side in COLORS:
        required = ["level", "observation_id", "window_start_s", "window_end_s"]
        if side == "HITLS":
            required.append("participant")
        try:
            gaze = pd.read_csv(detail / f"aoi_hierarchy_{side.lower()}.csv", usecols=required)
        except pd.errors.EmptyDataError:
            continue
        gaze = gaze[gaze["level"].eq("scenario")].drop_duplicates().copy()
        if gaze.empty:
            continue
        if side == "MITLS":
            clock = pd.read_csv(detail / "mitls_gaze_clock_alignment.csv").set_index("observation_id")
            offset = gaze["observation_id"].map(clock["trace_offset_s"])
            gaze["scenario"] = gaze["observation_id"]
        else:
            gaze["scenario"] = gaze["observation_id"].str.split("/", n=1).str[1]
            offset = gaze["observation_id"].map(
                lambda recording: _hitls_crosscheck_origin(
                    HITLS / recording.split("/", 1)[0] / "scenarios" / recording.split("/", 1)[1],
                )
            )
            gaze["observation_id"] = gaze["participant"]
        frames.append(pd.DataFrame({
            "source": side,
            "observation_id": gaze["observation_id"],
            "scenario": gaze["scenario"],
            "scenario_start_s": gaze["window_start_s"] - offset,
            "scenario_end_s": gaze["window_end_s"] - offset,
        }))
    if not frames:
        return pd.DataFrame(columns=[
            "source", "observation_id", "scenario", "scenario_start_s", "scenario_end_s",
        ])
    return pd.concat(frames, ignore_index=True)


def _bin_task_outcomes(tasks: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    """Assign assessable tasks to bins by their onset in the observed window."""
    task_keys = ["source", "observation_id", "scenario"]
    tasks = tasks.merge(windows, on=task_keys, how="inner", validate="many_to_one")
    tasks["hit"] = tasks["gaze_crosschecked"].astype("string").str.lower().map({"true": 1, "false": 0})
    elapsed = tasks["task_start_s"] - tasks["scenario_start_s"]
    remaining = tasks["scenario_end_s"] - tasks["task_start_s"]
    duration = tasks["scenario_end_s"] - tasks["scenario_start_s"]
    eligible = tasks["hit"].notna() & elapsed.ge(-ONSET_TOLERANCE_S) & remaining.gt(ONSET_TOLERANCE_S)
    progress = 100 * elapsed[eligible].clip(lower=0) / duration[eligible]
    tasks = tasks.loc[eligible, [*task_keys, "hit"]].copy()
    tasks["bin"] = np.searchsorted(BIN_EDGES, progress, side="right") - 1
    return tasks


def _summarize_progress(tasks: pd.DataFrame, conditions=CONDITIONS, model_pilot_pairs=None) -> pd.DataFrame:
    """Average unit rates equally and also retain the raw hit and miss counts."""
    units = tasks.groupby(["condition", "source", "bin", "observation_id"])["hit"].agg(
        hits="sum", assessable_tasks="size",
    )
    units["rate_pct"] = 100 * units["hits"] / units["assessable_tasks"]
    if model_pilot_pairs:
        rates = units.reset_index()
        custom = rates[rates["condition"].eq("TARC")].copy()
        model = custom["source"].eq("MITLS")
        custom.loc[model, "observation_id"] = custom.loc[model, "observation_id"].map(model_pilot_pairs)
        custom = custom.groupby(["condition", "source", "bin", "observation_id"], as_index=False).agg(
            rate_pct=("rate_pct", "mean"), hits=("hits", "sum"), assessable_tasks=("assessable_tasks", "sum"),
        )
        matched = custom.groupby(["bin", "observation_id"])["source"].transform("nunique").eq(2)
        units = pd.concat([rates[~rates["condition"].eq("TARC")], custom[matched]]).set_index(
            ["condition", "source", "bin", "observation_id"],
        )
    summary = units.groupby(level=["condition", "source", "bin"]).agg(
        mean_rate_pct=("rate_pct", "mean"),
        n_units=("rate_pct", "size"),
        hits=("hits", "sum"),
        assessable_tasks=("assessable_tasks", "sum"),
    )
    index = pd.MultiIndex.from_product(
        [conditions, COLORS, range(len(BIN_EDGES) - 1)], names=["condition", "source", "bin"],
    )
    summary = summary.reindex(index).reset_index()
    counts = ["n_units", "hits", "assessable_tasks"]
    summary[counts] = summary[counts].fillna(0).astype(int)
    summary["misses"] = summary["assessable_tasks"] - summary["hits"]
    summary["start_pct"] = BIN_EDGES[summary["bin"]]
    summary["end_pct"] = BIN_EDGES[summary["bin"] + 1]
    return summary.drop(columns="bin")


def _plot_progress(summary: pd.DataFrame, path: Path, conditions=CONDITIONS) -> None:
    fig, axes = plt.subplots(2, len(conditions), figsize=(max(5, 4.1 * len(conditions)), 6.4), layout="constrained", squeeze=False,
                            sharex=True, sharey="row", gridspec_kw={"height_ratios": [1.4, 1]})
    for index, condition in enumerate(conditions):
        rate_ax, count_ax = axes[:, index]
        for (side, color), shift, linestyle in zip(COLORS.items(), (-1.8, 1.8), ("-", "--")):
            group = summary[summary["condition"].eq(condition) & summary["source"].eq(side)]
            x = (group["start_pct"] + group["end_pct"]) / 2
            rate_ax.plot(x, group["mean_rate_pct"], color=color, linestyle=linestyle,
                         marker="o", linewidth=2, markersize=4)
            count_ax.bar(x + shift, group["hits"], width=3.6, color=color)
            count_ax.bar(x + shift, group["misses"], width=3.6, bottom=group["hits"],
                         color=color, alpha=0.27)
        rate_ax.set(title=condition, ylim=(0, 103))
        rate_ax.set_yticks(np.arange(0, 101, 20))
        count_ax.set(xlim=(0, 100), xlabel="Scenario progress (%)")
        count_ax.set_xticks(np.arange(0, 101, 20))
        for ax in (rate_ax, count_ax):
            ax.grid(axis="y", color="#E4E4E4", linewidth=0.7)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Mean gaze crosscheck rate (%)")
    axes[1, 0].set_ylabel("Assessable tasks")
    fig.suptitle("Gaze crosschecks through the observed scenario", fontsize=15)
    legend = [
        Line2D([], [], color=COLORS["MITLS"], marker="o", label="MITLS"),
        Line2D([], [], color=COLORS["HITLS"], marker="o", linestyle="--", label="HITLS"),
        Patch(facecolor="#555555", label="Hit"),
        Patch(facecolor="#555555", alpha=0.27, label="Miss"),
    ]
    fig.legend(handles=legend, loc="outside lower center", ncols=4, frameon=False)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _plot_progress_correlation(summary: pd.DataFrame, path: Path, conditions=CONDITIONS) -> None:
    """Compare MITLS and HITLS rates in the same observed-progress bins."""
    rates = summary.pivot(
        index=["condition", "start_pct", "end_pct"], columns="source", values="mean_rate_pct",
    ).reindex(columns=["HITLS", "MITLS"])
    fig, axes = plt.subplots(1, len(conditions), figsize=(max(5, 3.8 * len(conditions)), 4.5),
                             sharex=True, sharey=True, squeeze=False)
    axes = axes[0]
    fig.subplots_adjust(left=0.08, right=0.88, top=0.78, bottom=0.18, wspace=0.12)
    for condition, ax in zip(conditions, axes):
        paired = rates.loc[condition].dropna()
        progress = paired.index.to_frame(index=False).mean(axis=1)
        ax.plot([0, 100], [0, 100], color="#929292", linestyle="--", linewidth=1, zorder=1)
        points = ax.scatter(
            paired["HITLS"], paired["MITLS"], c=progress, cmap="viridis", vmin=0, vmax=100,
            s=48, edgecolors="white", linewidth=0.65, zorder=2,
        )
        varying = len(paired) >= 3 and paired.nunique().gt(1).all()
        statistics = "r and ρ undefined"
        if varying:
            r = pearson_r(paired["HITLS"], paired["MITLS"])[0]
            rho = spearman_r(paired["HITLS"], paired["MITLS"])[0]
            statistics = f"r = {r:+.2f}   ρ = {rho:+.2f}"
        ax.set(
            xlim=(-3, 104), ylim=(-3, 104),
            aspect="equal",
        )
        ax.set_title(f"{condition}\n{statistics}   |   {len(paired)} bins", fontsize=11)
        ax.set_xticks(np.arange(0, 101, 20))
        ax.set_yticks(np.arange(0, 101, 20))
        ax.grid(alpha=0.25)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("MITLS crosscheck rate (%)")
    color_axis = fig.add_axes([0.916, 0.20, 0.015, 0.56])
    fig.colorbar(points, cax=color_axis, ticks=[0, 25, 50, 75, 100],
                 label="Scenario progress at bin midpoint (%)")
    fig.suptitle("Gaze crosscheck rates in matched scenario bins", fontsize=14, y=0.97)
    fig.supxlabel("HITLS crosscheck rate (%)", y=0.085, fontsize=11)
    fig.text(0.5, 0.035, "Each dot is one 10% progress bin. The dashed line shows equal rates.",
             ha="center", fontsize=9)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_crosscheck_progress(output: Path, details: dict[str, Path], model_pilot_pairs=None) -> None:
    frames = []
    for condition, detail in details.items():
        tasks = pd.read_csv(detail / "crosscheck_task_observations.csv")
        aligned = _bin_task_outcomes(tasks, _scenario_windows(detail))
        frames.append(aligned.assign(condition=condition))
    conditions = tuple(details)
    summary = _summarize_progress(pd.concat(frames, ignore_index=True), conditions, model_pilot_pairs)
    summary.to_csv(output / "crosscheck_progress.csv", index=False)
    _plot_progress(summary, output / "figures" / "crosscheck_progress.png", conditions)
    _plot_progress_correlation(summary, output / "figures" / "crosscheck_progress_correlation.png", conditions)
