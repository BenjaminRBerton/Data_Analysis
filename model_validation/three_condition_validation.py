"""Run current condition validators together and write a cross-condition report."""

from datetime import datetime
from pathlib import Path

from model_validation.condition_validation import (
    VALIDATION_RUNS,
    _load_model_runs,
    discover_hitls_conditions,
    run_condition_validation,
)

CONDITIONS = ("TARS", "TARP-F", "TARP-S")


def run_three_condition_validation(n_reps: int = 20, *, exclude_outliers: bool = False) -> Path:
    """Rebuild detail from recordings before comparing the same three conditions."""
    if n_reps < 1:
        raise ValueError("At least one MITLS repetition is required")
    available = discover_hitls_conditions()
    for condition in CONDITIONS:
        if condition not in available:
            raise ValueError(f"No HITLS condition found for {condition}")
        _load_model_runs(f"MBDT-{condition}", n_reps, latest_repetitions=True)

    stamp = datetime.now().strftime("%Y_%m_%d_%H_%M_%S_%f")
    output = VALIDATION_RUNS / f"three_condition_{stamp}"
    details = {}
    for condition in CONDITIONS:
        print(f"\n=== {condition}: MITLS vs HITLS ===", flush=True)
        details[condition] = run_condition_validation(
            model_condition=f"MBDT-{condition}", hitls_condition=condition,
            n_reps=n_reps, exclude_outliers=exclude_outliers, output_parent=output / "details",
            latest_repetitions=True, export_unit_observations=True,
            use_observed_scenario_end=True,
        )

    from model_validation.three_condition_analysis import write_analysis

    write_analysis(output, details)
    return output
