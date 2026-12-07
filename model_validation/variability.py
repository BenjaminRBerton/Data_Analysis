"""Compare unit-level spread and matched-pilot condition changes."""

from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CHECK_TASKS = (
    ("BEFORE TAKEOFF", "eicas", "checked"),
    ("BEFORE TAKEOFF", "anti-coll light switch", "on"),
    ("TAKEOFF", "cas", "check clear"),
    ("TAKEOFF", "engine spool", "check even"),
    ("ENG FAILURE DURING TAKEOFF", "airspeed", "check v2"),
    ("ENG FAILURE DURING TAKEOFF", "autopilot", "engage"),
    ("ENG FAILURE DURING TAKEOFF", "alarm", "announce"),
    ("ENGINE FIRE", "chrono", "start"),
)
AOIS = {"PFD": "PFD", "TARS": "TARS display", "ND": "ND", "Outside_Window": "Outside window"}
LATENCY_CUES = {
    "before_takeoff_eicas_check": "EICAS check",
    "takeoff_throttles": "Takeoff throttles",
    "engine_failure_landing_gear_up": "Engine-failure gear-up",
    "engine_fire_throttle_idle": "Affected throttle to idle",
    "engine_fire_immediate_action_check": "Immediate action check",
}
BOOTSTRAP_DRAWS = 5_000
MIN_BOOTSTRAP_N = 5
PRIMARY = "primary"
GEAR_ONLY = "gear_up_endpoint_sensitivity"
SIDES = ("MITLS", "HITLS")


def shared_crosscheck_rates(details, feature_keys):
    """Score the same eight tasks for every eligible run or pilot."""
    keys = ["procedure", "task_object", "task_value"]
    task_panel = pd.DataFrame(CHECK_TASKS, columns=keys)
    rates = []
    for condition, directory in details.items():
        observations = pd.read_csv(directory / "crosscheck_task_observations.csv", dtype="string")
        observations["value"] = observations["gaze_crosschecked"].str.lower().map({"true": 1, "false": 0})
        observations = observations.dropna(subset=["observation_id", "value"])
        observations["procedure"] = observations["procedure"].str.strip().str.upper()
        for key in keys[1:]:
            observations[key] = observations[key].str.strip().str.casefold()
        matched = observations.merge(task_panel, on=keys)
        per_task = matched.groupby(["source", "observation_id", *keys])["value"].mean()
        per_unit = per_task.groupby(level=["source", "observation_id"]).agg(value="mean", occurrences="size")
        complete = per_unit[per_unit["occurrences"].eq(len(CHECK_TASKS))].reset_index()
        rates.append(complete.assign(condition=condition, value=complete["value"] * 100))
    frame = pd.concat(rates, ignore_index=True).rename(columns={"source": "side", "observation_id": "unit_id"})
    return frame.assign(domain="crosscheck", metric="shared_tasks").reindex(
        columns=["condition", "side", "unit_id", *feature_keys, "value", "occurrences"], fill_value="",
    )


def _selected_units(primary, gear_only, crosscheck, procedures):
    domain = primary["domain"]
    procedure = primary["procedure"].isin(procedures)
    aoi = primary["metric"].isin(AOIS)
    selected = primary[
        domain.eq("scenario_timing")
        | (domain.eq("procedure_timing") & procedure)
        | (domain.eq("scenario_aoi") & aoi)
        | (domain.eq("procedure_aoi") & aoi & procedure)
        | (domain.eq("action_latency") & primary["mapping_id"].isin(LATENCY_CUES))
    ]
    return pd.concat([selected.assign(sample=PRIMARY), crosscheck.assign(sample=PRIMARY),
                      gear_only.assign(sample=GEAR_ONLY)], ignore_index=True)


def _sd(values):
    if len(values) < 2:
        return np.nan
    return np.std(values, ddof=1) if np.ptp(values) > 0 else 0.0


def _iqr(values):
    if len(values) < 2:
        return np.nan
    low, high = np.quantile(values, [0.25, 0.75])
    return high - low


def _ratio(model, human):
    return model / human if human > 0 else np.nan


def _bootstrap(values, statistic, rng):
    samples = rng.choice(values, size=(BOOTSTRAP_DRAWS, len(values)), replace=True)
    return statistic(samples)


def _resampled_sd(samples):
    return np.where(np.ptp(samples, axis=1) > 0, samples.std(axis=1, ddof=1), 0.0)


def _interval(draws):
    finite = draws[np.isfinite(draws)]
    if len(finite) < 0.95 * BOOTSTRAP_DRAWS:
        return np.nan, np.nan
    return tuple(np.quantile(finite, [0.025, 0.975]))


def _within(units, feature_keys, rng):
    rows = []
    keys = ["sample", "condition", *feature_keys]
    for key, group in units.groupby(keys, sort=False):
        condition = key[1]
        if condition == "TARC":
            paired = group.pivot(index="unit_id", columns="side", values="value").reindex(columns=SIDES).dropna()
            model, human = (paired[side].to_numpy() for side in SIDES)
        else:
            model, human = [group.loc[group["side"].eq(side), "value"].to_numpy() for side in SIDES]
        model_sd, human_sd = _sd(model), _sd(human)
        ratio = _ratio(model_sd, human_sd)
        low = high = np.nan
        if min(len(model), len(human)) >= MIN_BOOTSTRAP_N and np.isfinite(ratio):
            if condition == "TARC":
                indices = rng.integers(len(model), size=(BOOTSTRAP_DRAWS, len(model)))
                boot_model, boot_human = (_resampled_sd(values[indices]) for values in (model, human))
            else:
                boot_model, boot_human = (_bootstrap(values, _resampled_sd, rng) for values in (model, human))
            draws = np.divide(boot_model, boot_human, out=np.full(BOOTSTRAP_DRAWS, np.nan), where=boot_human > 0)
            low, high = _interval(draws)
        rows.append(dict(zip(keys, key), mitls_n=len(model), hitls_n=len(human),
                         mitls_sd=model_sd, hitls_sd=human_sd, mitls_iqr=_iqr(model), hitls_iqr=_iqr(human),
                         sd_ratio=ratio, sd_ratio_ci_low=low, sd_ratio_ci_high=high))
    return pd.DataFrame(rows, columns=[*keys, "mitls_n", "hitls_n", "mitls_sd", "hitls_sd", "mitls_iqr",
                                       "hitls_iqr", "sd_ratio", "sd_ratio_ci_low", "sd_ratio_ci_high"])


def _between(units, conditions, feature_keys, rng):
    rows = []
    keys = ["sample", *feature_keys]
    fixed = units.loc[units["condition"].ne("TARC")]
    for key, group in fixed.groupby(keys, sort=False):
        human = group[group["side"].eq("HITLS")].pivot(index="unit_id", columns="condition", values="value")
        model = group[group["side"].eq("MITLS")]
        for before, after in combinations(conditions, 2):
            pilots = human.reindex(columns=[before, after]).dropna()
            change = (pilots[after] - pilots[before]).to_numpy()
            first, second = [model.loc[model["condition"].eq(c), "value"].to_numpy() for c in (before, after)]
            if min(len(first), len(second), len(change)) == 0:
                continue
            model_change = second.mean() - first.mean()
            human_change = change.mean()
            low = high = np.nan
            if min(len(first), len(second), len(change)) >= MIN_BOOTSTRAP_N:
                start, end, paired = [_bootstrap(v, lambda d: d.mean(axis=1), rng) for v in (first, second, change)]
                low, high = _interval(end - start - paired)
            rows.append(dict(zip(keys, key), condition_from=before, condition_to=after,
                             mitls_n_from=len(first), mitls_n_to=len(second), hitls_paired_n=len(change),
                             mitls_change=model_change, hitls_change=human_change, hitls_change_sd=_sd(change),
                             change_error=model_change - human_change, change_error_ci_low=low,
                             change_error_ci_high=high))
    return pd.DataFrame(rows, columns=[*keys, "condition_from", "condition_to", "mitls_n_from", "mitls_n_to",
                                      "hitls_paired_n", "mitls_change", "hitls_change", "hitls_change_sd",
                                      "change_error", "change_error_ci_low", "change_error_ci_high"])


def _headline(frame):
    """Select scenario timing and common-task gaze for the report tables."""
    return frame[frame["domain"].eq("scenario_timing") | frame["domain"].eq("crosscheck")]


def _outcome_label(row):
    if row.domain == "scenario_timing":
        return ("Scenario duration (gear-up only)", "s") if row.sample == GEAR_ONLY else ("Scenario duration", "s")
    return f"Gaze crosscheck ({len(CHECK_TASKS)} shared tasks)", "pp"


def _fmt_interval(low, high):
    return f"[{low:.2f}, {high:.2f}]" if np.isfinite(low) and np.isfinite(high) else "—"


def _plot_spread(within, conditions, path):
    featured = within[within["sample"].eq(PRIMARY) & within["domain"].isin(
        {"scenario_timing", "scenario_aoi", "crosscheck", "action_latency"}
    )].copy()
    featured["label"] = [
        AOIS[row.metric] + " dwell share" if row.domain == "scenario_aoi" else
        LATENCY_CUES[row.mapping_id] + " latency" if row.domain == "action_latency" else _outcome_label(row)[0]
        for row in featured.itertuples()
    ]
    labels = list(dict.fromkeys(featured["label"]))
    if not labels:
        return
    fig, axes = plt.subplots(1, len(conditions), figsize=(3 * len(conditions) + 2, 0.37 * len(labels) + 2.0),
                             sharex=True, sharey=True, squeeze=False, layout="constrained")
    for ax, condition in zip(axes.flat, conditions):
        rows = featured[featured["condition"].eq(condition)].set_index("label").reindex(labels)
        positions = np.arange(len(labels))
        ax.axvline(1, color="#777777", linestyle="--", linewidth=1)
        ax.hlines(positions, rows["sd_ratio_ci_low"], rows["sd_ratio_ci_high"], color="#41648A", linewidth=2)
        ax.scatter(rows["sd_ratio"], positions, s=26, color="#20466F", zorder=3)
        ax.set(title=condition, yticks=positions, yticklabels=labels, xlim=(0, None))
        ax.grid(axis="y", color="#DDDDDD", linewidth=0.6)
    axes[0, 0].invert_yaxis()
    fig.suptitle("Within-condition variability · sample SD ratios with 95% intervals")
    fig.supxlabel("MITLS SD / HITLS SD")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_variability(output, primary, gear_only, crosscheck, conditions, feature_keys, procedures, domain_units):
    """Write the variability tables and return the compact report section."""
    rng = np.random.default_rng(2026)
    units = _selected_units(primary, gear_only, crosscheck, procedures)
    within = _within(units, feature_keys, rng)
    between = _between(units, tuple(c for c in conditions if c != "TARC"), feature_keys, rng)
    for filename, frame in (("within_condition_variability.csv", within), ("between_condition_variability.csv", between)):
        frame.assign(units=frame["domain"].map(domain_units)).to_csv(output / filename, index=False)
    crosscheck.to_csv(output / "variability_crosscheck_units.csv", index=False)
    figure = "figures/variability_sd_ratios.png"
    _plot_spread(within, conditions, output / figure)
    lines = [
        "", "## Variability within conditions", "",
        "SD and IQR describe the spread across independent model runs and pilots. A ratio of 1 indicates "
        "equal sample SDs. For TARC, the model and pilot values are paired by allocation, so this spread "
        "also reflects differences across allocations when TARC is included.", "",
        "| Outcome | Condition | MITLS SD (n) | HITLS SD (n) | SD ratio | 95% interval |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in _headline(within).itertuples():
        label, unit = _outcome_label(row)
        ratio = f"{row.sd_ratio:.2f}" if np.isfinite(row.sd_ratio) else "—"
        model = f"{row.mitls_sd:.2f} {unit} ({row.mitls_n})" if np.isfinite(row.mitls_sd) else f"— ({row.mitls_n})"
        human = f"{row.hitls_sd:.2f} {unit} ({row.hitls_n})" if np.isfinite(row.hitls_sd) else f"— ({row.hitls_n})"
        lines.append(f"| {label} | {row.condition} | {model} | {human} | {ratio} | "
                     f"{_fmt_interval(row.sd_ratio_ci_low, row.sd_ratio_ci_high)} |")
    lines.extend(["", "[All within-condition SDs, IQRs and intervals](within_condition_variability.csv) · "
                  "[Shared-task gaze rates by pilot or run](variability_crosscheck_units.csv)"])
    if (output / figure).is_file():
        lines.append(f"[SD ratios for timing, gaze and selected action latencies]({figure})")
    if not between.empty:
        lines.extend([
            "", "## Changes between fixed conditions", "",
            "HITLS changes use pilots observed in both conditions for the outcome. MITLS changes use "
            "independent runs from each condition. The gap is the MITLS change minus the HITLS change.", "",
            "| Outcome | Contrast | MITLS change | HITLS change (pilots) | Gap | 95% interval |",
            "|---|---|---:|---:|---:|---:|",
        ])
        for row in _headline(between).itertuples():
            label, unit = _outcome_label(row)
            lines.append(f"| {label} | {row.condition_to} − {row.condition_from} | {row.mitls_change:+.2f} {unit} | "
                         f"{row.hitls_change:+.2f} {unit} ({row.hitls_paired_n}) | {row.change_error:+.2f} {unit} | "
                         f"{_fmt_interval(row.change_error_ci_low, row.change_error_ci_high)} |")
        lines.extend(["", "[All condition contrasts, sample sizes and within-pilot change SDs](between_condition_variability.csv)"])
    return lines
