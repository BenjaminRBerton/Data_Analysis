"""Unit-weighted agreement and statistical summaries of current validation exports."""

import json
import os
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, kruskal, mannwhitneyu, wilcoxon
from statsmodels.stats.multitest import multipletests

from model_validation.condition_validation import (
    GAZE_AOI_ORDER, MITLS_OUTPUT, PROCEDURE_ORDER, ROOT, TIMING_OTHER_PROCEDURE,
    _aligned_events, _te_production_rate,
)
from model_validation.crosscheck_progress import write_crosscheck_progress
from model_validation.error_detection_comparison import error_report_section, write_error_detection_comparison
from model_validation.outliers import outlier_mask
from model_validation.shared.stats import pearson_r, rmse, spearman_r
from model_validation.three_condition_validation import CONDITIONS
from model_validation.variability import CHECK_TASKS, LATENCY_CUES, shared_crosscheck_rates, write_variability

SIDES = ("MITLS", "HITLS")
COLORS = dict(zip(SIDES, ("#C44E52", "#4878CF")))
FEATURE_COLUMNS = ["procedure", "task_object", "task_value", "metric", "mapping_id", "mapping_kind"]
CELL_KEYS = ["domain", *FEATURE_COLUMNS]
SAMPLES = ("primary", "tukey_sensitivity", "gear_up_endpoint_sensitivity")
TIMING_COLUMNS = ["aligned_scenario", *PROCEDURE_ORDER, TIMING_OTHER_PROCEDURE]
DOMAIN_UNITS = {
    "scenario_timing": "s", "procedure_timing": "s", "task_timing": "s", "action_latency": "s",
    "scenario_aoi": "pp", "procedure_aoi": "pp", "task_aoi": "pp", "crosscheck": "pp",
    "crosscheck_decision": "pp", "workload_proxy": "scale points", "jae": "JAE index",
    "te_production_rate": "productions/min",
}
TUKEY_DOMAINS = {"task_timing", "action_latency", "scenario_aoi", "procedure_aoi", "task_aoi"}
EXCLUDED_ACTION_MAPPINGS = {
    "after_takeoff_gear_up": "The 300-second look-back can match an earlier gear-up command "
    "to a later checklist item.",
}
SHAPE_DOMAINS = {"procedure_timing", "task_timing", "action_latency",
                 "scenario_aoi", "procedure_aoi", "task_aoi"}
MW_DOMAINS = SHAPE_DOMAINS | {"scenario_timing", "crosscheck"}
SCALAR_DOMAINS = {"scenario_timing", "crosscheck", "crosscheck_decision", "workload_proxy", "jae"}
WORKLOAD_CHANNELS = {
    "weighted_score": "Overall",
    "mental_demand": "Cognitive",
    "temporal_demand": "Perceptual",
    "physical_demand": "Motor",
}
NASA_TLX_OUTCOMES = {
    "weighted_score": "Weighted composite",
    "mental_demand": "Mental demand",
    "physical_demand": "Physical demand",
    "temporal_demand": "Temporal demand",
    "performance": "Performance",
    "effort": "Effort",
    "frustration": "Frustration",
}
TREND_FIGURES = {
    "scenario_timing_trends.png": "Scenario duration by condition",
    "procedure_timing_trends.png": "Procedure durations by condition",
    "scenario_aoi_trends.png": "Scenario gaze allocation by condition",
    "procedure_aoi_trend.png": "Procedure gaze allocation by condition",
    "crosscheck_trends.png": "Gaze crosscheck rate by condition",
}
TREND_CONDITIONS = ("TARS", "TARP-S", "TARP-F")
TREND_STYLES = [
    ("mitls_mean", "MITLS", "#A93639", -0.16, "-"),
    ("hitls_mean", "HITLS", "#315DAB", 0.16, "--"),
]
AOI_LABELS = {
    "TARS": "TARS display", "PFD": "PFD", "ND": "ND",
    "pedestal": "Pedestal", "Outside_Window": "Outside window",
    "no_intersection": "No intersection", "untracked": "Untracked",
}


def _outcome_conditions(conditions, domain):
    return tuple(c for c in conditions if c != "TARC" or domain != "workload_proxy")


def _legacy_te_rate(row):
    """Recover the original aligned span from older timing exports."""
    duration = pd.to_numeric(row.get("raw_aligned_scenario_s"), errors="coerce")
    if not np.isfinite(duration) or duration <= 0:
        return np.nan
    archive = MITLS_OUTPUT / "old_output"
    for root in (MITLS_OUTPUT, archive, *archive.glob("????_??_??")):
        path = root / row["source"] / "team-analyzer" / "cassandra_converted.csv"
        if path.is_file():
            events = _aligned_events(path, allow_partial=True)
            if events:
                return _te_production_rate(path, [events[0], {"timestamp": events[0]["timestamp"] + duration}])
    return np.nan


def _extract_recordings(directory, manifest, condition):
    """Reshape existing domain observations without inheriting detail-plot outlier flags."""
    def read(name):
        try:
            return pd.read_csv(directory / f"{name}.csv", keep_default_na=False)
        except pd.errors.EmptyDataError:
            return pd.DataFrame()

    for side in SIDES:
        if side == "MITLS":
            timing = read("mitls_timing_observations").assign(unit_id=lambda d: d["source"])
        else:
            timing = read("hitls_timing_observations").assign(unit_id=lambda d: d["participant"])
        for column in TIMING_COLUMNS:
            scenario = column == "aligned_scenario"
            eligible = timing["endpoint"].isin({"gear_handle_up", "last_recorded_task", "matched_hitls_last_task"})
            if not scenario:
                eligible &= pd.to_numeric(timing[column], errors="coerce").gt(0)
            yield timing.assign(
                side=side, domain="scenario_timing" if scenario else "procedure_timing",
                procedure="" if scenario else column, metric="elapsed", value=timing[column],
                primary_eligible=eligible,
            )
        if side == "MITLS":
            rates = timing["te_productions_per_min"] if "te_productions_per_min" in timing else timing.apply(
                _legacy_te_rate, axis=1,
            )
            yield timing.assign(side=side, domain="te_production_rate", metric="t-e",
                                value=rates)

        aoi = read(f"aoi_hierarchy_{side.lower()}")
        if not aoi.empty:
            aoi["unit_id"] = aoi["observation_id"] if side == "MITLS" else aoi["participant"]
            yield aoi.assign(
                side=side, domain=aoi["level"] + "_aoi", metric=aoi["aoi"],
                value=aoi["gaze_time_percentage"], primary_eligible=True,
            )

    task = read("task_timing_observations")
    if not task.empty:
        yield task.assign(
            unit_id=task["source"].str.split("/", n=1).str[0], domain="task_timing",
            metric="elapsed", value=task["duration_s"],
        )

    actions = read("action_latency_observations")
    if not actions.empty:
        actions = actions[
            actions["status"].eq("matched") & ~actions["mapping_id"].isin(EXCLUDED_ACTION_MAPPINGS)
        ]
        yield actions.assign(
            unit_id=actions["observation_id"].where(actions["side"].eq("MITLS"), actions["participant"]),
            domain="action_latency", metric=actions["component"], value=actions["latency_s"],
        )

    crosscheck = read("crosscheck_observation_summary")
    yield crosscheck.assign(
        side=lambda d: d["source"], unit_id=lambda d: d["observation_id"],
        domain=lambda d: d["method"].map({"gaze": "crosscheck", "production_decision": "crosscheck_decision"}),
        metric=lambda d: d["method"], value=lambda d: d["rate_pct"],
        primary_eligible=crosscheck["status"].eq("assessed"),
    )
    if condition != "TARC":
        workload = read("workload_observations")
        yield workload[workload["metric"].isin(WORKLOAD_CHANNELS)].assign(domain="workload_proxy")

    if not manifest["model_aggregate"]:
        return
    aggregate = ROOT / manifest["model_aggregate"]
    aggregate_manifest = json.loads((aggregate / "aggregate_manifest.json").read_text(encoding="utf-8"))
    repetitions = pd.read_csv(aggregate / aggregate_manifest["repetition_metrics_file"])
    if {"Source_Run", "JAE_Data"} <= set(repetitions):
        yield repetitions[repetitions["Source_Run"].isin(manifest["model_source_runs"])].assign(
            side="MITLS", domain="jae", metric="JAE", unit_id=lambda d: d["Source_Run"],
            value=lambda d: d["JAE_Data"], source=lambda d: d["Source_Run"],
        )


def _unit_tables(details, manifests):
    raw_columns = ["condition", "side", "unit_id", *CELL_KEYS, "value", "primary_eligible", "source",
                   "observation_id", "endpoint", "endpoint_procedure", "endpoint_task", "endpoint_value",
                   "recording_coverage"]
    observations = []
    for condition, directory in details.items():
        for frame in _extract_recordings(directory, manifests[condition], condition):
            if not frame.empty:
                observations.append(frame.assign(condition=condition).reindex(columns=raw_columns))
    raw = pd.concat(observations, ignore_index=True)
    raw["primary_eligible"] = raw["primary_eligible"].ne(False)
    raw["value"] = pd.to_numeric(raw["value"], errors="coerce")
    for column in FEATURE_COLUMNS:
        raw[column] = raw[column].fillna("").str.strip()
    raw["procedure"] = raw["procedure"].str.upper()
    for column in ("task_object", "task_value"):
        raw[column] = raw[column].str.casefold()

    usable = raw[np.isfinite(raw["value"]) & raw["unit_id"].ne("") & raw["unit_id"].notna()]
    keys = ["condition", "side", *CELL_KEYS]
    primary = (
        usable[usable["primary_eligible"]].groupby([*keys, "unit_id"], sort=False)["value"]
        .agg(value="mean", occurrences="size").reset_index()
    )
    primary = _pair_custom_condition(primary, manifests)
    primary["excluded_tukey"] = False
    eligible = primary["domain"].isin(TUKEY_DOMAINS)
    primary.loc[eligible, "excluded_tukey"] = (
        primary[eligible].groupby(keys, sort=False)["value"].transform(lambda x: outlier_mask(x, True))
    )
    alternative = (
        usable[usable["domain"].eq("scenario_timing") & usable["endpoint"].eq("gear_handle_up")]
        .groupby([*keys, "unit_id"], sort=False)["value"]
        .agg(value="mean", occurrences="size").reset_index()
    )
    return raw, primary, _pair_custom_condition(alternative, manifests)


def _pair_custom_condition(units, manifests):
    mapping = manifests.get("TARC", {}).get("model_pilot_pairs")
    if not mapping:
        return units
    custom = units[units["condition"].eq("TARC") & units["domain"].ne("te_production_rate")].copy()
    model = custom["side"].eq("MITLS")
    custom.loc[model, "unit_id"] = custom.loc[model, "unit_id"].map(mapping)
    paired_keys = ["condition", *CELL_KEYS, "unit_id"]
    custom = custom.groupby([*paired_keys, "side"], as_index=False).agg(
        value=("value", "mean"), occurrences=("occurrences", "sum"),
    )
    return _restrict_custom_pairs(pd.concat([
        units[units["condition"].ne("TARC") | units["domain"].eq("te_production_rate")], custom,
    ], ignore_index=True))


def _restrict_custom_pairs(units):
    is_custom = units["condition"].eq("TARC") & units["domain"].ne("te_production_rate")
    custom = units[is_custom]
    shared = custom.groupby(["condition", *CELL_KEYS, "unit_id"])["side"].transform("nunique").eq(2)
    return pd.concat([units[~is_custom], custom[shared]], ignore_index=True)


def _cell_results(raw, units, sample):
    rows = []
    scope = raw[["condition", *CELL_KEYS]].drop_duplicates()
    if sample == "gear_up_endpoint_sensitivity":
        scope = scope[scope["domain"].eq("scenario_timing")]
    groups = {
        key: group for key, group in units.groupby(["condition", *CELL_KEYS, "side"], sort=False)
    }
    for key in scope.itertuples(index=False, name=None):
        condition, domain, *_ = key
        record = dict(zip(["condition", *CELL_KEYS], key))
        record.update(sample=sample, units=DOMAIN_UNITS[domain])
        for side in SIDES:
            group = groups.get((*key, side))
            prefix = side.lower()
            values = group["value"] if group is not None else pd.Series(dtype=float)
            record.update({
                f"{prefix}_n": len(values), f"{prefix}_mean": values.mean(),
                f"{prefix}_sd": values.std(ddof=1), f"{prefix}_median": values.median(),
            })
        model, human = record["mitls_mean"], record["hitls_mean"]
        difference = model - human
        record.update(bias=difference, absolute_error=abs(difference))
        record["ape_pct"] = (
            100 * abs(difference) / human
            if human > 0 and domain not in {"action_latency", "workload_proxy"} else np.nan
        )
        rows.append(record)
    return pd.DataFrame(rows)


def _paired_correlations(pairs):
    model, human = pairs["mitls_mean"], pairs["hitls_mean"]
    variable = len(pairs) >= 3 and model.nunique() > 1 and human.nunique() > 1
    return {
        "pearson_r": pearson_r(model, human)[0] if variable else np.nan,
        "spearman_rho": spearman_r(model, human)[0] if variable else np.nan,
    }


def _scores(group):
    valid = group.dropna(subset=["mitls_mean", "hitls_mean"])
    model, human = valid["mitls_mean"], valid["hitls_mean"]
    return {
        "available_cells": len(group), "matched_cells": len(valid),
        "rmse": rmse(model, human), "mae": valid["absolute_error"].mean(),
        "mean_bias": valid["bias"].mean(), "mape_pct": valid["ape_pct"].mean(),
        "mape_cells": int(valid["ape_pct"].count()),
        **_paired_correlations(valid),
    }


def _profiles(cells, conditions=CONDITIONS):
    rows = []
    for sample, sample_cells in cells.groupby("sample", sort=False):
        shapes = sample_cells[sample_cells["domain"].isin(SHAPE_DOMAINS) |
                              sample_cells["domain"].eq("scenario_timing")]
        valid = shapes.dropna(subset=["mitls_mean", "hitls_mean"])
        common_keys = valid.groupby(CELL_KEYS, sort=False)["condition"].nunique()
        common_keys = common_keys[common_keys == len(conditions)].index.to_frame(index=False)
        common = shapes.merge(common_keys, on=CELL_KEYS)
        for profile, frame in [("within_condition", shapes), ("common_features", common)]:
            for (condition, domain, units), group in frame.groupby(["condition", "domain", "units"], sort=False):
                rows.append(dict(sample=sample, profile=profile, condition=condition, domain=domain,
                                 units=units, metric="", **_scores(group)))
        for (domain, units), group in shapes.groupby(["domain", "units"], sort=False):
            rows.append(dict(sample=sample, profile="pooled_condition_features", condition="all", domain=domain,
                             units=units, metric="", **_scores(group)))
        for (domain, units), group in common.groupby(["domain", "units"], sort=False):
            scores = _scores(group)
            scores.update(pearson_r=np.nan, spearman_rho=np.nan)
            rows.append(dict(sample=sample, profile="pooled_common_errors", condition="all", domain=domain,
                             units=units, metric="", **scores))
            feature_means = group.groupby(CELL_KEYS, sort=False)[["mitls_mean", "hitls_mean"]].mean()
            rows.append(dict(
                sample=sample, profile="condition_averaged_features", condition="all", domain=domain,
                units=units, metric="", available_cells=len(feature_means), matched_cells=len(feature_means),
                **_paired_correlations(feature_means),
            ))
        scalar = sample_cells[sample_cells["domain"].isin(SCALAR_DOMAINS)]
        for (domain, metric, units), group in scalar.groupby(["domain", "metric", "units"], sort=False):
            scores = _scores(group)
            expected = len(_outcome_conditions(conditions, domain))
            if expected < 3 or scores["matched_cells"] != expected:
                scores.update(pearson_r=np.nan, spearman_rho=np.nan)
            rows.append(dict(sample=sample, profile="condition_trend", condition="all", domain=domain,
                             units=units, metric=metric, **scores))
    profiles = pd.DataFrame(rows)
    profiles.insert(profiles.columns.get_loc("pearson_r") + 1, "r_squared", profiles["pearson_r"].pow(2))
    return profiles


def _statistical_tests(primary, conditions=CONDITIONS):
    """Use independent source samples within conditions and participant blocks across HITLS conditions."""
    rows = []

    def add(family, test, statistic, p_value, **details):
        rows.append(dict(family=family, test=test, statistic=statistic, p_raw=p_value, **details))

    same_condition = primary[primary["domain"].isin(MW_DOMAINS)]
    for key, group in same_condition.groupby(["condition", *CELL_KEYS], sort=False):
        if key[0] == "TARC":
            paired = group.pivot(index="unit_id", columns="side", values="value").reindex(columns=SIDES).dropna()
            if len(paired) >= 5:
                difference = np.round(paired["MITLS"] - paired["HITLS"], 12)
                stat, p = (0.0, 1.0) if difference.eq(0).all() else wilcoxon(difference, method="auto")
                add("TARC_paired_MITLS_vs_HITLS", "Wilcoxon signed-rank", stat, p,
                    **dict(zip(["condition", *CELL_KEYS], key)), side="MITLS vs HITLS",
                    n_a=len(paired), n_b=len(paired), effect=np.median(difference),
                    effect_type="median paired difference", paired_ids=" ".join(paired.index))
            continue
        model, human = [group.loc[group["side"].eq(side), "value"].to_numpy() for side in SIDES]
        if min(len(model), len(human)) < 5:
            continue
        result = mannwhitneyu(model, human, alternative="two-sided", method="asymptotic")
        labels = dict(zip(["condition", *CELL_KEYS], key))
        add("MITLS_vs_HITLS", "Mann–Whitney U", result.statistic, result.pvalue, **labels,
            side="MITLS vs HITLS", n_a=len(model), n_b=len(human),
            effect=2 * result.statistic / (len(model) * len(human)) - 1, effect_type="Cliff delta")

    for (side, domain, metric), group in primary[primary["domain"].isin(SCALAR_DOMAINS)].groupby(
        ["side", "domain", "metric"], sort=False
    ):
        labels = dict(side=side, domain=domain, metric=metric)
        outcome_conditions = _outcome_conditions(conditions, domain)
        if len(outcome_conditions) < 3:
            continue
        if side == "HITLS":
            paired = group.pivot(index="unit_id", columns="condition", values="value").reindex(columns=outcome_conditions)
            paired = paired.dropna()
            arrays = [paired[condition].to_numpy() for condition in outcome_conditions]
            if len(paired) < 5:
                continue
            if np.all(paired.to_numpy() == paired.to_numpy()[:, :1]):
                statistic, p_value = 0.0, 1.0
            else:
                statistic, p_value = friedmanchisquare(*arrays)
            add("condition_omnibus", "Friedman", statistic, p_value, **labels, condition="all",
                n_a=len(paired), n_b=len(paired), n_c=len(paired),
                effect=statistic / (len(paired) * (len(outcome_conditions) - 1)), effect_type="Kendall W",
                paired_ids=" ".join(paired.index))
        else:
            arrays = [group.loc[group["condition"].eq(condition), "value"].to_numpy()
                      for condition in outcome_conditions]
            if min(map(len, arrays)) < 5:
                continue
            statistic, p_value = (0.0, 1.0) if np.ptp(np.concatenate(arrays)) == 0 else kruskal(*arrays)
            add("condition_omnibus", "Kruskal–Wallis", statistic, p_value, **labels, condition="all",
                n_a=len(arrays[0]), n_b=len(arrays[1]), n_c=len(arrays[2]))

        for (a, va), (b, vb) in combinations(zip(outcome_conditions, arrays), 2):
            if side == "HITLS":
                # Round differences only for rank ties due to floating-point subtraction.
                difference = np.round(va - vb, 12)
                stat, p = (0.0, 1.0) if np.all(difference == 0) else wilcoxon(
                    difference, alternative="two-sided", zero_method="wilcox", method="auto"
                )
                test, effect, kind = "Wilcoxon signed-rank", np.median(difference), "median paired difference"
            else:
                stat, p = mannwhitneyu(va, vb, alternative="two-sided", method="asymptotic")
                test, effect, kind = "Mann–Whitney U", 2 * stat / (len(va) * len(vb)) - 1, "Cliff delta"
            add("condition_pairwise", test, stat, p, **labels, condition=f"{a} vs {b}",
                n_a=len(va), n_b=len(vb), effect=effect, effect_type=kind,
                paired_ids=" ".join(paired.index) if side == "HITLS" else "")

    tests = pd.DataFrame(rows)
    if not tests.empty:
        tests["p_holm"] = tests.groupby("family", sort=False)["p_raw"].transform(
            lambda p: multipletests(p, method="holm")[1]
        )
        tests["reject_at_0_05"] = tests["p_holm"] <= 0.05
    return tests


def _plot_profiles(cells, output, conditions=CONDITIONS):
    """Small multiples retain the condition and original units of a cell."""
    features = {
        "procedure_timing": "procedure",
        "task_timing": "task",
        "action_latency": "mapped action",
        "scenario_aoi": "area of interest",
        "procedure_aoi": "procedure and area of interest",
    }
    for domain, frame in cells.dropna(subset=["mitls_mean", "hitls_mean"]).groupby("domain", sort=False):
        if domain not in features:
            continue
        units = "%" if domain.endswith("_aoi") else DOMAIN_UNITS[domain]
        lower = min(frame["hitls_mean"].min(), frame["mitls_mean"].min())
        upper = max(frame["hitls_mean"].max(), frame["mitls_mean"].max())
        padding = max((upper - lower) * 0.05, 0.01)
        limits = (lower - padding, upper + padding)
        fig, axes = plt.subplots(1, len(conditions), figsize=(max(5, 3.45 * len(conditions)), 4.0),
                                 layout="constrained", squeeze=False)
        axes = axes[0]
        for condition, ax in zip(conditions, axes):
            group = frame[frame["condition"].eq(condition)]
            ax.plot(limits, limits, color="#777777", linestyle="--", linewidth=1)
            ax.scatter(group["hitls_mean"], group["mitls_mean"], color="#2A6686", alpha=0.7, s=21)
            if domain == "scenario_aoi":
                for row in group.itertuples():
                    ax.annotate(row.metric, (row.hitls_mean, row.mitls_mean), xytext=(4, 4),
                                textcoords="offset points", fontsize=7)
            ax.set(xlabel=f"HITLS mean ({units})", xlim=limits, ylim=limits,
                   title=f"{condition} · {len(group)} matched points", aspect="equal")
        axes[0].set_ylabel(f"MITLS mean ({units})")
        fig.suptitle(domain.replace("_", " ").capitalize().replace("aoi", "AoI"))
        fig.supxlabel(
            f"Each dot compares means for one {features[domain]}. "
            "The dashed line shows equal means.",
            fontsize=9,
        )
        fig.savefig(output / f"{domain}_agreement.png", dpi=180)
        plt.close(fig)


def _plot_conditions(primary, output, conditions=CONDITIONS):
    """Show participant and run distributions for the directly compared outcomes."""
    selected = primary[primary["domain"].isin({"scenario_timing", "crosscheck", "workload_proxy"})]
    groups = list(selected.groupby(["domain", "metric"], sort=False))
    if not groups:
        return
    fig, axes = plt.subplots(
        (len(groups) + 1) // 2, 2, figsize=(10, 3.2 * ((len(groups) + 1) // 2)),
        squeeze=False, layout="constrained",
    )
    rng = np.random.default_rng(0)
    for ax, ((domain, metric), group) in zip(axes.flat, groups):
        shown_conditions = _outcome_conditions(conditions, domain)
        for side, offset in zip(SIDES, (-0.17, 0.17)):
            for index, condition in enumerate(shown_conditions):
                values = group.loc[
                    group["side"].eq(side) & group["condition"].eq(condition), "value"
                ].to_numpy()
                if not values.size:
                    continue
                position = index + offset
                color = COLORS[side]
                if values.size > 1 and np.ptp(values) > 0:
                    violin = ax.violinplot(
                        [values], positions=[position], widths=0.29, showextrema=False,
                    )
                    for body in violin["bodies"]:
                        body.set_facecolor(color)
                        body.set_edgecolor(color)
                        body.set_alpha(0.25)
                        body.set_zorder(2)
                jitter = rng.uniform(-0.06, 0.06, values.size) if values.size > 1 else [0]
                ax.scatter(position + jitter, values, s=14, color=color, alpha=0.65, zorder=3)
                ax.scatter(position, values.mean(), color=color, marker="D", s=44,
                           edgecolor="white", linewidth=0.75, zorder=4)
        title = {
            "scenario_timing": "Aligned scenario duration",
            "crosscheck": (f"Gaze crosscheck rate ({len(CHECK_TASKS)} shared tasks)"
                           if metric == "shared_tasks" else "Gaze crosscheck rate"),
        }
        workload = {
            "weighted_score": "Overall utilization / weighted NASA-TLX",
            "mental_demand": "Cognitive utilization / mental demand",
            "temporal_demand": "Perceptual utilization / temporal demand",
            "physical_demand": "Motor utilization / physical demand",
        }
        ax.set(title=title.get(domain, workload.get(metric, metric)),
               ylabel="%" if domain.startswith("crosscheck") else DOMAIN_UNITS[domain],
               xlim=(-0.45, len(shown_conditions) - 0.55))
        ax.set_xticks(range(len(shown_conditions)), shown_conditions)
        ax.grid(axis="y", color="#D9D9D9", linewidth=0.6, alpha=0.65, zorder=0)
    for ax in list(axes.flat)[len(groups):]:
        ax.set_visible(False)
    legend = [
        Line2D([], [], color=COLORS[side], marker="o", linestyle="none", label=side) for side in SIDES
    ]
    legend.append(Line2D([], [], color="#454545", marker="D", linestyle="none", label="Sample mean"))
    fig.legend(handles=legend, loc="outside upper center", ncols=3, frameon=False)
    fig.savefig(output / "condition_outcomes.png", dpi=180)
    plt.close(fig)


def _draw_trend_bars(ax, means, *, digits=2, compact=False):
    """Draw both condition trends on an already configured axis."""
    x = np.arange(len(means))
    for field, _, color, offset, linestyle in TREND_STYLES:
        heights = means[field].to_numpy()
        if not np.isfinite(heights).any():
            continue
        positions = x + offset
        bars = ax.bar(positions, heights, 0.32, color=color, alpha=0.28, zorder=2)
        ax.plot(positions, heights, color=color, linewidth=1.65 if compact else 2.5,
                linestyle=linestyle, marker="o", markeredgecolor="white", markeredgewidth=0.8,
                markersize=4 if compact else 5, zorder=4)
        labels = [
            "" if not np.isfinite(value)
            else f"<{10 ** -digits:.{digits}f}" if 0 < value < 0.5 * 10 ** -digits
            else f"{value:.{digits}f}"
            for value in heights
        ]
        ax.bar_label(
            bars, labels=labels, padding=3 if compact else 5, color=color,
            fontsize=7 if compact else 9, zorder=5,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 0.5},
        )
    ax.set_xticks(x, means.index)
    ax.grid(axis="y", color="#DFDFDF", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)


def _add_trend_legend(fig):
    handles = [
        Line2D([], [], color=color, linestyle=linestyle, marker="o", label=side)
        for _, side, color, _, linestyle in TREND_STYLES
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=2, frameon=False)


def _plot_trend_panels(panels, title, ylabel, output):
    """Draw connected bars for the two sources on the same scale."""
    ncols = 2 if len(panels) > 1 else 1
    nrows = (len(panels) + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(11 if ncols == 2 else 8.1, 3.05 * nrows if ncols == 2 else 4.9),
        squeeze=False, sharey=True, layout="constrained",
    )
    maximum = max(means.max().max() for _, means in panels)
    for ax, (label, means) in zip(axes.flat, panels):
        _draw_trend_bars(ax, means)
        if ncols > 1:
            ax.set_title(label, loc="left", fontsize=11)
        ax.set_ylim(0, maximum * 1.16)
    for ax in list(axes.flat)[len(panels):]:
        ax.set_visible(False)
    _add_trend_legend(fig)
    fig.suptitle(title)
    fig.supylabel(ylabel)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _plot_outcome_trends(cells, output, conditions=TREND_CONDITIONS):
    """Produce connected bar charts from the primary cell means."""
    procedures = dict(zip(
        [*PROCEDURE_ORDER, TIMING_OTHER_PROCEDURE.upper()],
        [*PROCEDURE_ORDER, TIMING_OTHER_PROCEDURE],
    ))
    specs = [
        ("scenario_timing", "metric", "Mean scenario duration (s)", {"elapsed": "Aligned scenario duration"}),
        ("procedure_timing", "procedure", "Mean procedure duration (s)", procedures),
        ("scenario_aoi", "metric", "Mean share of observed scenario time (%)",
         {aoi: AOI_LABELS.get(aoi, aoi) for aoi in GAZE_AOI_ORDER}),
        ("crosscheck", "metric", "Mean gaze crosscheck rate (%)", {"gaze": "Gaze crosscheck rate"}),
    ]
    for domain, feature, ylabel, labels in specs:
        filename = f"{domain}_trends.png"
        selected = cells[cells["domain"].eq(domain)]
        panels = []
        for feature_id, label in labels.items():
            means = selected[selected[feature].eq(feature_id)].set_index("condition").reindex(
                conditions
            )[["mitls_mean", "hitls_mean"]]
            if means.max().gt(0).any():
                panels.append((label, means))
        if panels:
            _plot_trend_panels(panels, TREND_FIGURES[filename], ylabel, output / filename)
    _plot_procedure_aoi_trends(cells, output, conditions)


def _plot_procedure_aoi_trends(cells, output, conditions=TREND_CONDITIONS):
    """Show procedure-by-AoI condition trends on a shared percentage scale."""
    selected = cells[cells["domain"].eq("procedure_aoi")]
    recorded_procedures, recorded_aois = set(selected["procedure"]), set(selected["metric"])
    procedures = [name for name in PROCEDURE_ORDER if name in recorded_procedures]
    aois = [name for name in GAZE_AOI_ORDER if name in recorded_aois]
    if not procedures or not aois:
        return
    means = selected.set_index(["procedure", "metric", "condition"])[["mitls_mean", "hitls_mean"]]
    fig, axes = plt.subplots(
        len(procedures), len(aois), figsize=(2.65 * len(aois) + 2, 1.55 * len(procedures) + 1.2),
        squeeze=False, sharex=True, sharey=True, layout="constrained",
    )
    for row, procedure in enumerate(procedures):
        for column, aoi in enumerate(aois):
            ax = axes[row, column]
            index = pd.MultiIndex.from_product([[procedure], [aoi], conditions])
            _draw_trend_bars(ax, means.reindex(index), digits=1, compact=True)
            ax.set_ylim(0, 114)
            ax.set_yticks([0, 50, 100])
            ax.tick_params(labelsize=8)
            if row == 0:
                ax.set_title(AOI_LABELS.get(aoi, aoi))
        label = procedure.replace("ENG FAILURE DURING TAKEOFF", "ENG FAILURE\nDURING TAKEOFF")
        axes[row, 0].set_ylabel(label, rotation=0, ha="right", va="center", labelpad=14, fontsize=9)
    _add_trend_legend(fig)
    fig.suptitle("Procedure gaze allocation by condition")
    fig.supylabel("Mean share of procedure time (%)")
    fig.savefig(output / "procedure_aoi_trend.png", dpi=180)
    plt.close(fig)


def _plot_workload_correlations(workload: pd.DataFrame, output: Path, conditions=CONDITIONS) -> None:
    """Compare NASA-TLX ratings with QN-ACTR channels across condition means."""
    columns = pd.MultiIndex.from_tuples([
        *(("MITLS", metric) for metric in WORKLOAD_CHANNELS),
        *(("HITLS", metric) for metric in NASA_TLX_OUTCOMES),
    ], names=["side", "metric"])
    means = workload.pivot_table(
        index="condition", columns=["side", "metric"], values="value", aggfunc="mean",
    ).reindex(index=conditions, columns=columns)
    model = means["MITLS"].to_numpy()
    human = means["HITLS"].to_numpy()
    fig, axes = plt.subplots(
        1, 2, figsize=(10.4, 5.7), sharey=True, layout="constrained",
        gridspec_kw={"wspace": 0.09},
    )
    cmap = plt.get_cmap("RdBu_r").with_extremes(bad="#E5E5E5")
    for ax, title, correlation in zip(
        axes, ("Pearson r", "Spearman ρ"), (pearson_r, spearman_r),
    ):
        values = np.full((human.shape[1], model.shape[1]), np.nan)
        for row, ratings in enumerate(human.T):
            for column, utilization in enumerate(model.T):
                if (np.isfinite(ratings).all() and np.isfinite(utilization).all()
                        and np.ptp(ratings) > 0 and np.ptp(utilization) > 0):
                    values[row, column] = correlation(ratings, utilization)[0]
        heatmap = ax.imshow(values, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
        for (row, column), value in np.ndenumerate(values):
            ax.text(
                column, row, f"{value:+.3f}" if np.isfinite(value) else "—",
                ha="center", va="center", color="white" if abs(value) >= 0.65 else "#222222",
            )
        ax.set_xticks(range(len(WORKLOAD_CHANNELS)), WORKLOAD_CHANNELS.values())
        ax.set_yticks(range(len(NASA_TLX_OUTCOMES)), NASA_TLX_OUTCOMES.values())
        ax.set_xlabel("QN-ACTR utilization")
        ax.set_title(title)
        ax.tick_params(length=0)
    axes[0].set_ylabel("NASA-TLX measure")
    fig.colorbar(heatmap, ax=axes, ticks=[-1, -0.5, 0, 0.5, 1], shrink=0.9, label="Correlation")
    fig.suptitle("Workload correlations across conditions", fontsize=15)
    fig.savefig(output / "workload_correlations.png", dpi=180)
    plt.close(fig)


def _write_tarc_agreement(primary, output, labels):
    """Score each pilot pairing before any pooling across custom allocations."""
    custom = primary[primary["condition"].eq("TARC")]
    paired = custom.pivot(index=["unit_id", *CELL_KEYS], columns="side", values="value").reindex(columns=SIDES)
    paired = paired.dropna().rename(columns={"MITLS": "mitls_mean", "HITLS": "hitls_mean"}).reset_index()
    paired["tarc"] = paired["unit_id"].map(labels)
    paired["bias"] = paired["mitls_mean"] - paired["hitls_mean"]
    paired["absolute_error"] = paired["bias"].abs()
    paired["ape_pct"] = (100 * paired["absolute_error"] / paired["hitls_mean"]).where(
        paired["hitls_mean"].gt(0) & paired["domain"].ne("action_latency"),
    )
    paired.to_csv(output / "tarc_paired_values.csv", index=False)
    rows = []
    for (pilot, domain), group in paired.groupby(["unit_id", "domain"]):
        rows.append(dict(tarc=labels[pilot], participant=pilot, domain=domain, metric="", **_scores(group)))
    for domain, group in paired.groupby("domain"):
        rows.append(dict(tarc="Pooled", participant="", domain=domain, metric="", **_scores(group)))
    result = pd.DataFrame(rows)
    result.insert(result.columns.get_loc("pearson_r") + 1, "r_squared", result["pearson_r"].pow(2))
    result.to_csv(output / "tarc_paired_metrics.csv", index=False)
    _plot_tarc_pairs(paired, output / "figures" / "tarc_paired_outcomes.png")
    return result


def _plot_tarc_pairs(paired, output):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.1), layout="constrained")
    for ax, domain, title, unit in zip(
        axes, ("scenario_timing", "crosscheck"), ("Aligned scenario duration", "Gaze crosscheck rate"), ("s", "%"),
    ):
        group = paired[paired["domain"].eq(domain)]
        values = np.concatenate([group["hitls_mean"], group["mitls_mean"]])
        if values.size:
            lo, hi = values.min(), values.max()
            pad = max((hi - lo) * 0.15, 1.0)
            limits = (lo - pad, hi + pad)
            ax.plot(limits, limits, linestyle="--", color="#83909A", linewidth=1)
            ax.scatter(group["hitls_mean"], group["mitls_mean"], color="#2A6686")
            for row in group.itertuples():
                ax.annotate(row.unit_id, (row.hitls_mean, row.mitls_mean), xytext=(4, 4),
                            textcoords="offset points", fontsize=8)
            ax.set(xlim=limits, ylim=limits, aspect="equal")
        score = _scores(group)
        r = score["pearson_r"]
        summary = f"r = {r:+.3f} · R² = {r**2:.1%}" if np.isfinite(r) else "r and R² unavailable"
        ax.set(title=f"{title}\n{summary} · {len(group)} pilot pairs",
               xlabel=f"HITLS ({unit})", ylabel=f"MITLS ({unit})")
        ax.grid(alpha=0.25)
    fig.suptitle("TARC validation by pilot and custom allocation", fontsize=15)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def write_analysis(output, details):
    conditions = tuple(details)
    trends = tuple(c for c in (*TREND_CONDITIONS, "TARC") if c in conditions)
    manifests = {
        condition: json.loads((directory / "validation_manifest.json").read_text(encoding="utf-8"))
        for condition, directory in details.items()
    }
    raw, primary, alternative = _unit_tables(details, manifests)
    raw.to_csv(output / "recording_values.csv", index=False)
    primary.to_csv(output / "unit_values.csv", index=False)
    alternative.to_csv(output / "gear_up_endpoint_unit_values.csv", index=False)
    endpoints = raw[raw["side"].eq("HITLS") & raw["domain"].eq("scenario_timing")]
    endpoints[[
        "condition", "unit_id", "source", "endpoint", "endpoint_procedure", "endpoint_task",
        "endpoint_value", "value",
    ]].rename(columns={"unit_id": "participant", "value": "elapsed_s"}).to_csv(
        output / "hitls_scenario_endpoints.csv", index=False,
    )
    if "TARC" in conditions:
        tarc = raw.loc[raw["condition"].eq("TARC") & raw["domain"].eq("scenario_timing")].copy()
        tarc["participant"] = tarc["unit_id"].where(
            tarc["side"].eq("HITLS"), tarc["unit_id"].map(manifests["TARC"]["model_pilot_pairs"]),
        )
        endpoint_fields = ["endpoint_procedure", "endpoint_task", "endpoint_value"]
        gear_up = tarc["side"].eq("MITLS") & tarc["endpoint"].eq("gear_handle_up")
        tarc.loc[gear_up, endpoint_fields] = ["AFTER TAKEOFF", "LANDING GEAR Handle", "UP"]
        tarc.sort_values(["participant", "side", "source"])[[
            "participant", "side", "source", "endpoint", *endpoint_fields, "value", "primary_eligible",
        ]].rename(columns={"value": "elapsed_s"}).to_csv(output / "tarc_scenario_endpoints.csv", index=False)
    tukey = primary[~primary["excluded_tukey"]]
    if "TARC" in conditions:
        tukey = _restrict_custom_pairs(tukey)
    samples = (primary, tukey, alternative)
    cells = pd.concat(
        [_cell_results(raw, units, sample) for sample, units in zip(SAMPLES, samples)], ignore_index=True,
    )
    cells.to_csv(output / "cell_agreement.csv", index=False)
    profiles = _profiles(cells, conditions)
    profiles.to_csv(output / "agreement_profiles.csv", index=False)
    tests = _statistical_tests(primary, conditions)
    tests.to_csv(output / "statistical_tests.csv", index=False)
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    tarc_metrics = None
    if "TARC" in conditions:
        ids = manifests["TARC"]["model_pilot_pairs"]
        labels = {pilot: "-".join(name.split("_")[1].split("-")[:2]) for name, pilot in ids.items()}
        tarc_metrics = _write_tarc_agreement(primary, output, labels)
    primary_cells = cells[cells["sample"].eq("primary")]
    crosscheck_panel = _pair_custom_condition(shared_crosscheck_rates(details, CELL_KEYS), manifests)
    _plot_profiles(primary_cells, figures, conditions)
    _plot_conditions(pd.concat([primary, crosscheck_panel], ignore_index=True), figures, conditions)
    _plot_outcome_trends(primary_cells, figures, trends)
    write_crosscheck_progress(output, details, manifests.get("TARC", {}).get("model_pilot_pairs"))
    variability = write_variability(output, primary, alternative, crosscheck_panel, conditions,
                                    CELL_KEYS, PROCEDURE_ORDER, DOMAIN_UNITS)
    workload_conditions = _outcome_conditions(conditions, "workload_proxy")
    if len(workload_conditions) >= 3:
        workload = pd.concat([
            pd.read_csv(details[condition] / "workload_observations.csv").assign(condition=condition)
            for condition in workload_conditions
        ], ignore_index=True)
        _plot_workload_correlations(workload, figures, workload_conditions)
    manifest = {
        "conditions": {
            condition: {
                "detail_directory": os.path.relpath(details[condition], output),
                "model_aggregate": data["model_aggregate"],
                "selected_model_runs": data["model_source_runs"],
                "omitted_model_runs": data["model_omitted_source_runs"],
                "hitls_participant_roster": data["hitls_participants"],
                "hitls_last_recorded_endpoint_count": data["hitls_timing_last_recorded_count"],
                "detail_outlier_filtering": data["outlier_filtering"]["enabled"],
            }
            for condition, data in manifests.items()
        },
        "tarc_model_pilot_pairs": manifests.get("TARC", {}).get("model_pilot_pairs", {}),
        "primary_sampling": "Newest distinct run directories by timestamp within each latest MBDT aggregate",
        "hitls_endpoint_policy": {
            "scenario_timing": "Gear-up onset when recorded, otherwise last recorded task onset",
            "procedure_timing": "Completed procedures and observed portions through matched TARC endpoints",
            "task_timing_and_action_latency": "Recorded task intervals through the eligible scenario endpoint",
            "scenario_aoi": "Gear-up or last task onset in the eye-tracking export, where gaze is available",
            "procedure_and_task_aoi": "Observed eligible procedure or task windows where gaze is available",
        },
        "excluded_action_latency_mappings": EXCLUDED_ACTION_MAPPINGS,
        "variability_crosscheck_tasks": CHECK_TASKS,
        "variability_action_latency_mappings": LATENCY_CUES,
        "methods": "model_validation/three_condition_methods.md",
    }
    if "TARC" in conditions:
        manifest["tarc_endpoint_policy"] = "MITLS matches the task onset and occurrence of the HITLS endpoint."
    (output / "validation_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if all(condition in conditions for condition in CONDITIONS):
        write_error_detection_comparison(output, {c: details[c] for c in CONDITIONS},
                                         {"conditions": {c: manifest["conditions"][c] for c in CONDITIONS}})
    _write_report(output, manifest, cells, profiles, tests, variability, tarc_metrics=tarc_metrics)


def _correlation_fields(row):
    return [
        f"{row.pearson_r:.3f}" if np.isfinite(row.pearson_r) else "—",
        f"{row.r_squared:.1%}" if np.isfinite(row.r_squared) else "—",
        f"{row.spearman_rho:.3f}" if np.isfinite(row.spearman_rho) else "—",
    ]


def _tarc_pilot_agreement_table(tarc_metrics, audit, unmatched_endpoints):
    domains = {
        "scenario_timing": "Scenario timing",
        "procedure_timing": "Procedure timing",
        "task_timing": "Task timing",
        "scenario_aoi": "Scenario AoI",
        "procedure_aoi": "Procedure AoI",
        "task_aoi": "Task AoI",
        "action_latency": "Action latency",
        "crosscheck": "Gaze crosscheck",
    }
    status_labels = {
        "allocation_verified_no_hitls_flight": "No verified HITLS flight",
        "missing_model_recording": "MITLS log missing",
        "no_model_run": "No MITLS run",
    }
    individual = tarc_metrics[tarc_metrics["tarc"].ne("Pooled")]
    by_pilot = {
        key: group.set_index("domain")
        for key, group in individual.groupby(["tarc", "participant"], sort=False)
    }
    roster = (
        audit.groupby(["tarc", "participant"], sort=False)["status"]
        .agg(lambda statuses: "paired" if "paired" in statuses.values else statuses.iloc[0])
        .reset_index()
    )
    roster = roster.sort_values("participant")

    def mean_cell(scores):
        valid = scores.dropna(subset=["pearson_r"])
        if valid.empty:
            return "—"
        return f"{valid.pearson_r.mean():+.3f} / {valid.r_squared.mean():.1%} ({len(valid)})"

    def table_row(values):
        return "| " + " | ".join(values) + " |"

    headers = ["TARC", "Pilot", "Status", *domains.values(), "Mean across domains"]
    lines = [
        "", "### Agreement by TARC allocation and pilot", "",
        "Each cell shows **Pearson r / R² (matched feature pairs)**. Correlations require at least three "
        "pairs and variation in both sources. Scenario duration and gaze crosscheck supply at most one pair "
        "per pilot. Their correlations across pilots appear in the paired agreement table above.", "",
        "The rightmost column averages the available r values and R² values separately with equal weight "
        "per scored domain. Its count is the number of scored domains. Compare these descriptive summaries "
        "across pilots with the same domains scored, and check the sign of r when interpreting R². "
        "In the bottom row, each domain averages the available pilots equally and the count is the "
        "number of pilots.", "",
        table_row(headers),
        table_row(["---"] * 3 + ["---:"] * (len(headers) - 3)),
    ]
    for row in roster.itertuples(index=False):
        scores = by_pilot.get((row.tarc, row.participant))
        result = []
        for domain in domains:
            if scores is None or domain not in scores.index:
                result.append("—")
                continue
            value = scores.loc[domain]
            count = int(value.matched_cells)
            if np.isfinite(value.pearson_r):
                result.append(f"{value.pearson_r:+.3f} / {value.r_squared:.1%} ({count})")
            else:
                result.append(f"— ({count})")
        status = status_labels.get(row.status, row.status.replace("_", " ").capitalize())
        if scores is None and row.participant in unmatched_endpoints:
            status = "MITLS endpoint task missing"
        summary = mean_cell(scores) if scores is not None else "—"
        lines.append(table_row([row.tarc, row.participant, status, *result, summary]))
    means = [mean_cell(individual[individual["domain"].eq(domain)]) for domain in domains]
    lines.append(table_row(["**Mean across pilots**", "—", "—", *means, "—"]))
    return lines


def _write_report(output, manifest, cells, profiles, tests, variability, *, tarc_metrics=None):
    conditions = tuple(manifest["conditions"])
    lines = [
        "# MITLS vs HITLS validation", "",
        "Primary results use one equally weighted value per replication or participant per cell.",
        "HITLS scenario timing ends at gear-up when recorded or at the last recorded task onset.",
        "Last-onset recordings contribute to scenario duration and scenario gaze where available.",
        "Task comparisons use observed intervals. Fixed-condition procedure comparisons use completed procedures, "
        "including those in early-ending flights. TARC uses intervals through the matched task onset. "
        "The primary analysis retains all eligible finite values.", "",
        "Combined action latency excludes AFTER TAKEOFF / LANDING GEAR Handle / UP because",
        "its 300-second look-back can match an earlier gear-up command to a later checklist item.", "",
        "See [methods](../../three_condition_methods.md) for formulas, hypothesis tests and domain rules.", "",
        "## Inputs", "",
    ]
    for condition, data in manifest["conditions"].items():
        detail = data["detail_directory"]
        detail_link = ("[Individual TARC details](tarc_pairs.md)" if condition == "TARC" else
                       f"[Condition detail]({detail}/summary_report.txt)")
        lines.append(
            f"- {condition} used {len(data['selected_model_runs'])} MITLS runs. "
            f"The HITLS roster contains {len(data['hitls_participant_roster'])} pilots after source recovery. "
            f"{detail_link}"
        )
    lines.extend([
        "", "### HITLS pilots contributing to selected outcomes", "",
        "| Condition | Scenario timing | Gear-up timing | Scenario AoI | Gaze crosscheck | Weighted NASA-TLX |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    coverage_columns = [
        ("primary", "scenario_timing", "elapsed"),
        ("gear_up_endpoint_sensitivity", "scenario_timing", "elapsed"),
        ("primary", "scenario_aoi", "TARS"),
        ("primary", "crosscheck", "gaze"),
        ("primary", "workload_proxy", "weighted_score"),
    ]
    counts = {
        (row.condition, row.sample, row.domain, row.metric): row.hitls_n
        for row in cells.itertuples()
        if (row.sample, row.domain, row.metric) in coverage_columns
    }
    for condition in conditions:
        values = [str(counts.get((condition, *column), 0)) for column in coverage_columns]
        if condition == "TARC":
            values[-1] = "—"
        lines.append(f"| {condition} | {' | '.join(values)} |")
    lines.extend(["", "## Aligned scenario duration and gaze crosscheck", "",
                  "| Outcome | Condition | MITLS mean (n) | HITLS mean (n) | MITLS − HITLS |",
                  "|---|---|---:|---:|---:|"])
    outcomes = {"scenario_timing": "Scenario duration", "crosscheck": "Gaze crosscheck"}
    for row in cells[cells["sample"].eq("primary") & cells["domain"].isin(outcomes)].itertuples():
        lines.append(f"| {outcomes[row.domain]} | {row.condition} | {row.mitls_mean:.2f} ({row.mitls_n}) | "
                     f"{row.hitls_mean:.2f} ({row.hitls_n}) | {row.bias:+.2f} {row.units} |")
    lines.extend(["", "## Timing endpoint sensitivity", "",
                  "The gear-up-only comparison shows how excluding the last-onset recordings changes the HITLS mean.", "",
                  "| Condition | Primary HITLS mean (n) | Gear-up-only mean (n) | Last-onset recordings |",
                  "|---|---:|---:|---:|"])
    scenario = cells[cells["domain"].eq("scenario_timing")].set_index(["condition", "sample"])
    for condition in conditions:
        if (condition, "primary") not in scenario.index:
            continue
        main = scenario.loc[condition, "primary"]
        alternate = scenario.loc[condition, "gear_up_endpoint_sensitivity"]
        last_count = manifest["conditions"][condition]["hitls_last_recorded_endpoint_count"]
        lines.append(f"| {condition} | {main.hitls_mean:.2f} s ({main.hitls_n}) | "
                     f"{alternate.hitls_mean:.2f} s ({alternate.hitls_n}) | {last_count} |")
    lines.extend(variability)
    model_metrics = {"jae": "JAE", "te_production_rate": "t-e production rate"}
    model_only = cells[cells["sample"].eq("primary") & cells["domain"].isin(model_metrics) & cells["mitls_n"].gt(0)]
    if not model_only.empty:
        lines.extend([
            "", "## MITLS-only execution metrics", "",
            "The t-e production rate counts selected Cognitive_Model productions whose names begin with "
            "`t-e-`, per minute of aligned scenario time.", "",
            "| Metric | Condition | Runs | Mean | SD |",
            "|---|---|---:|---:|---:|",
        ])
        for row in model_only.itertuples():
            sd = f"{row.mitls_sd:.3f}" if np.isfinite(row.mitls_sd) else "—"
            lines.append(f"| {model_metrics[row.domain]} ({row.units}) | {row.condition} | "
                         f"{row.mitls_n} | {row.mitls_mean:.3f} | {sd} |")
    shared_heading = (
        "Agreement over shared features using group means" if "TARC" in conditions
        else "Agreement over features present in every condition"
    )
    lines.extend(["", f"## {shared_heading}", "",
                  "R² is Pearson r squared, expressed as the share of variation in HITLS means "
                  "accounted for by a linear fit with an intercept using the MITLS means.", ""])
    if "TARC" in conditions:
        lines.extend([
            "Each TARC allocation is specific to one pilot. The TARC group-mean rows use the same "
            "eligible pilots on both sides, then average each feature across pilots before computing error. "
            "For scenario duration this produces one cell whose RMSE is the absolute difference between "
            "the two group means. The paired TARC table below scores errors within each pilot’s allocation first.", "",
        ])
    lines.extend([
                  "| Domain | Condition | Cells | RMSE | MAPE % (n) | Pearson r | R² | Spearman ρ |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    common = profiles[profiles["sample"].eq("primary") & profiles["profile"].eq("common_features")]
    for row in common.itertuples():
        mape = f"{row.mape_pct:.2f} ({row.mape_cells})" if row.mape_cells else "—"
        condition = "TARC (group mean)" if row.condition == "TARC" else row.condition
        lines.append(f"| {row.domain} | {condition} | {row.matched_cells} | {row.rmse:.2f} {row.units} | "
                     f"{mape} | {' | '.join(_correlation_fields(row))} |")
    overall_labels = {
        "scenario_timing": "Scenario duration", "procedure_timing": "Procedure timing",
        "task_timing": "Task timing", "action_latency": "Action latency",
        "scenario_aoi": "Scenario AoI gaze share", "procedure_aoi": "Procedure AoI gaze share",
        "task_aoi": "Task AoI gaze share",
    }
    workload_outcomes = {
        "weighted_score": "Weighted NASA-TLX Composite Score vs. QN-ACTR Overall Utilization",
        "mental_demand": "NASA-TLX Mental Demand vs. QN-ACTR Cognitive SubNetwork Utilization",
        "temporal_demand": "NASA-TLX Temporal Demand vs. QN-ACTR Perceptual SubNetwork Utilization",
        "physical_demand": "NASA-TLX Physical Demand vs. QN-ACTR Motor SubNetwork Utilization",
    }
    if tarc_metrics is not None:
        lines.extend([
            "", "## Paired agreement across pilot-specific TARC allocations", "",
            "Each pair joins one HITLS pilot to MITLS results for that pilot’s verified allocation and the "
            "same feature. Multiple MITLS replications are averaged within the allocation before pairing. "
            "RMSE is the square root of the mean of squared MITLS minus HITLS differences across these pairs. "
            "Scenario duration has one pair per pilot. Domains with multiple features can include several "
            "pairs per pilot, so pilots with more matched features contribute more pairs.", "",
            "| Outcome | Paired observations | RMSE | MAPE % (n) | Pearson r | R² | Spearman ρ |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        paired = tarc_metrics[tarc_metrics["tarc"].eq("Pooled")]
        for domain in (*overall_labels, "crosscheck"):
            for row in paired[paired["domain"].eq(domain)].itertuples():
                label = overall_labels.get(domain, "Gaze crosscheck")
                mape = f"{row.mape_pct:.2f} ({row.mape_cells})" if row.mape_cells else "—"
                lines.append(f"| {label} | {row.matched_cells} | {row.rmse:.2f} {DOMAIN_UNITS[domain]} | "
                             f"{mape} | {' | '.join(_correlation_fields(row))} |")
        lines.extend(["", "[Metrics by allocation](tarc_paired_metrics.csv) · "
                      "[Observed MITLS and HITLS pairs](tarc_paired_values.csv)"])
        audit_path = output / "allocation_verification.csv"
        if audit_path.is_file():
            endpoints = pd.read_csv(output / "tarc_scenario_endpoints.csv")
            unmatched_endpoints = set(endpoints.loc[
                endpoints["endpoint"].eq("matched_task_unavailable"), "participant",
            ])
            lines.extend(_tarc_pilot_agreement_table(tarc_metrics, pd.read_csv(audit_path), unmatched_endpoints))
    lines.extend([
        "", "## Overall MITLS–HITLS correlation", "",
        "**Pooled** uses one pair of means per matched feature and condition. "
        "**Condition-averaged** first averages each feature across all included conditions, giving each "
        "condition equal weight. Only features shared by both sources in all included conditions enter that column.",
        "",
        *(["TARC contributes one pair of group means per feature to this table.", ""] if "TARC" in conditions else []),
        "| Outcome | Pooled pairs | Pooled Pearson r | Pooled R² | Pooled Spearman ρ | "
        "Shared features | Averaged Pearson r | Averaged R² | Averaged Spearman ρ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    overall = profiles[profiles["sample"].eq("primary") & profiles["profile"].isin(
        ["pooled_condition_features", "condition_averaged_features"]
    )].set_index(["profile", "domain"])
    for domain, label in overall_labels.items():
        fields = []
        for profile in ("pooled_condition_features", "condition_averaged_features"):
            if (profile, domain) not in overall.index:
                fields.extend(["—", "—", "—", "—"])
                continue
            row = overall.loc[(profile, domain)]
            fields.append(str(int(row.matched_cells)))
            fields.extend(_correlation_fields(row))
        lines.append(f"| {label} | {' | '.join(fields)} |")
    lines.extend([
        "", "These correlations are descriptive. Cells can share pilots, model runs, and gaze windows. "
        "Each coefficient requires at least three pairs and variation in both sources. "
        "Gaze crosscheck and workload outcomes are shown under Condition trends.",
    ])
    trend_scope = (
        "Timing and gaze correlations use the three fixed-condition means and one TARC group mean. "
        if "TARC" in conditions and len(conditions) == 4 else
        "A single TARC group mean is available for each outcome. "
        if conditions == ("TARC",) else f"Each correlation is based on {len(conditions)} condition means. "
    )
    workload_scope = ("Workload comparisons use NASA-TLX and QN-ACTR utilization for TARS, TARP-F, and TARP-S."
                      if len(_outcome_conditions(conditions, "workload_proxy")) >= 3 else "")
    lines.extend(["", "## Condition trends", "", (trend_scope + workload_scope).strip(), "",
                  "| Outcome | RMSE | MAPE % | Pearson r | R² | Spearman ρ |",
                  "|---|---:|---:|---:|---:|---:|"])
    trends = profiles[
        profiles["sample"].eq("primary") & profiles["profile"].eq("condition_trend")
    ]
    for row in trends.itertuples():
        if row.matched_cells != len(_outcome_conditions(conditions, row.domain)):
            continue
        label = (
            workload_outcomes[row.metric] if row.domain == "workload_proxy"
            else outcomes.get(row.domain, row.metric.replace("_", " ").title())
        )
        mape = f"{row.mape_pct:.2f}" if row.mape_cells else "—"
        lines.append(f"| {label} | {row.rmse:.2f} {row.units} | {mape} | {' | '.join(_correlation_fields(row))} |")
    lines.extend(error_report_section(output))
    if "TARC" in conditions:
        lines.extend([
            "", "## TARC pilot-custom allocations", "",
            "The numbered TARC runs follow the order of pilots with allocation exports. The logged human and "
            "autonomy roles and automation-performer delays must match the pilot's export on all observed shared "
            "task keys. A matching HITLS flight "
            "is verified separately. Unseen and unmapped tasks are recorded in the audit.", "",
            "Each TARC cell uses the same eligible pilots on both sides. If a pilot has multiple MITLS "
            "replications, their run means are averaged first. TARC source tests use paired pilot differences.", "",
            "Each MITLS run ends at the same task onset as its paired HITLS flight. When HITLS ends early, "
            "the endpoint is the same occurrence of the recorded procedure, task, and value. Scenario timing "
            "and gaze-based measures use the shared task boundary. Task and procedure agreement includes the "
            "observed features shared by both recordings before that boundary. "
            "If the corresponding onset cannot be found, that model run is ineligible for the bounded comparison.", "",
        ])
        if (output / "allocation_verification.csv").is_file():
            audit = pd.read_csv(output / "allocation_verification.csv")
            missing = audit.loc[audit["status"].eq("allocation_verified_no_hitls_flight"), "participant"].unique()
            if len(missing):
                lines.extend(["Allocation verified with no eligible HITLS TARC flight for "
                              + ", ".join(missing) + ".", ""])
        for name, label in [
            ("allocation_verification.csv", "Allocation verification and exclusions"),
            ("allocation_task_audit.csv", "Observed roles by task"), ("tarc_paired_metrics.csv", "Individual and pooled pair agreement"),
            ("tarc_paired_values.csv", "Matched pilot-by-feature values"), ("tarc_pairs.md", "Individual TARC validation reports"),
            ("tarc_scenario_endpoints.csv", "Paired scenario endpoints and elapsed times"),
            ("figures/tarc_paired_outcomes.png", "Pilot-paired scenario timing and crosscheck figure"),
        ]:
            if (output / name).is_file():
                lines.append(f"- [{label}]({name})")
    lines.extend(["", "## Statistical tests", ""])
    if not tests.empty:
        for family, group in tests.groupby("family", sort=False):
            lines.append(f"- {family.replace('_', ' ')} yielded {int(group['reject_at_0_05'].sum())} "
                         f"of {len(group)} Holm-adjusted p-values ≤ 0.05.")
    lines.extend(["", "## Outputs", "",
                  "- [Condition outcome figure](figures/condition_outcomes.png)"])
    if (output / "figures" / "workload_correlations.png").is_file():
        lines.append("- [NASA-TLX and QN-ACTR workload correlation heatmap](figures/workload_correlations.png)")
    for filename, label in TREND_FIGURES.items():
        if (output / "figures" / filename).is_file():
            lines.append(f"- [{label}](figures/{filename})")
    if (output / "figures" / "crosscheck_progress.png").is_file():
        lines.append("- [Gaze crosscheck rate and task counts through scenario time](figures/crosscheck_progress.png)")
        lines.append("- [Scenario progress crosscheck rates, hits, and misses](crosscheck_progress.csv)")
    if (output / "figures" / "crosscheck_progress_correlation.png").is_file():
        lines.append("- [MITLS–HITLS crosscheck correlation across scenario bins](figures/crosscheck_progress_correlation.png)")
    for path in sorted((output / "figures").glob("*_agreement.png")):
        label = path.stem.replace("_", " ").capitalize().replace("aoi", "AoI")
        lines.append(f"- [{label}]({path.relative_to(output)})")
    lines.extend([
                  "- [Cell-level agreement and sample sizes](cell_agreement.csv)",
                  "- [Agreement profiles and sensitivity analyses](agreement_profiles.csv)",
                  "- [Statistical tests and effect sizes](statistical_tests.csv)",
                  "- [Unit values and Tukey flags](unit_values.csv)",
                  "- [Recording-level values and eligibility](recording_values.csv)",
                  "- [HITLS scenario endpoints and durations](hitls_scenario_endpoints.csv)",
                  "- [Gear-up-only sensitivity unit values](gear_up_endpoint_unit_values.csv)",
                  "- [Input manifest](validation_manifest.json)", ""])
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
