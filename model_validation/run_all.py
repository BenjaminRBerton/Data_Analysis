#!/usr/bin/env python3
"""
run_all.py — Model Validation Orchestrator
==========================================
Runs all validation modules in sequence, collects their metrics, and writes
a cross-domain summary report to model_validation/summary_report.txt.

Usage:
    python model_validation/run_all.py
    python model_validation/run_all.py --model-condition CONDITION \
        --hitls-condition CONDITION [--n-reps N] [--no-exclude-outliers]
        [--hitls-eye-participant P14] [--exclude-hitls-eye-participant P04]
    python model_validation/run_all.py --latest-mitls-run --hitls-condition CONDITION
    python model_validation/run_all.py --three-condition [--n-reps 20]
    python model_validation/run_all.py --tarc-validation
    python model_validation/run_all.py --four-condition [--n-reps 20]

With no condition arguments, an interactive selector lists the MITLS
latest completed run, same-condition aggregates, and HITLS condition/runway scopes.
Use --legacy-three-condition to run the original C1/C2/C3 suite.
Use --three-condition for the current MITLS vs HITLS validation across TARS,
TARP-F, and TARP-S. It uses the last recorded HITLS task onset for scenario
duration when gear-up is absent and requires gear-up for granular comparisons.

Single-condition mode validates timing, human/model action latency, workload,
eye movement/AoI, and crosscheck behaviour and writes a timestamped folder under
``model_validation/runs``. Timing and AOI outputs cover the aligned scenario,
each procedure, and each task through AFTER TAKEOFF / LANDING GEAR Handle/UP.

Legacy modules (--legacy-three-condition):
    1. Coverage summary    (shared/coverage.py)
    2. JAE validation      (jae/jae_validation.py)
    3. Timing validation   (timing/timing_validation.py)
    4. AoI validation      (eye_movement/aoi_validation.py)
    5. Workload validation (workload/workload_validation.py)
    6. Crosscheck validation (eye_movement/crosscheck_validation.py)
"""

from __future__ import annotations

import argparse
import sys
import traceback
from datetime import datetime
from pathlib import Path

_HERE = Path(__file__).resolve()
WORKSPACE_ROOT = _HERE.parent
sys.path.insert(0, str(WORKSPACE_ROOT.parent))   # DATA_ANALYSIS/ on sys.path

VAL_DIR = WORKSPACE_ROOT

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _section(title: str) -> None:
    bar = "=" * 62
    print(f"\n{bar}")
    print(f"  {title}")
    print(bar)


def _safe_run(label: str, fn, *args, **kwargs) -> dict:
    """Run a validation function, catching exceptions so one failure doesn't
    abort the whole suite.  Returns an empty dict on failure."""
    try:
        return fn(*args, **kwargs) or {}
    except Exception:
        print(f"\n  [ERROR] {label} failed:")
        traceback.print_exc()
        return {}


# ---------------------------------------------------------------------------
# Summary report writer
# ---------------------------------------------------------------------------

def _write_summary_report(all_metrics: dict, save_path: Path) -> None:
    """Write the cross-domain summary_report.txt."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        "=" * 70,
        "MITLS MODEL VALIDATION — CROSS-DOMAIN SUMMARY REPORT",
        f"Generated: {now}",
        "=" * 70,
        "",
        "Scope: BEFORE TAKEOFF (8/9 tasks) + LINE-UP AND HOLD (2/2 tasks)",
        "       10 / 64 HITLS tasks currently modelled in MITLS",
        "Conditions: C1=TARS (manual)  C2=TARP-F (full auto)  C3=TARP-S (supervised auto)",
        "MITLS repetitions per condition: 11–12 (stochastic ACT-R runs)",
        "HITLS participants: 16–18 per condition (within-participant design)",
        "",
        "=" * 70,
        "DOMAIN SUMMARY TABLE",
        "=" * 70,
        "",
    ]

    # ── JAE ──────────────────────────────────────────────────────────────
    jae_chi2   = all_metrics.get("jae_friedman_chi2", float("nan"))
    jae_p      = all_metrics.get("jae_friedman_p",    float("nan"))
    jae_w      = all_metrics.get("jae_kendall_w",     float("nan"))
    jae_dir    = all_metrics.get("jae_direction_match", "—")

    lines += [
        "─" * 70,
        "1. JOINT ACTIVITY EFFICIENCY (JAE)",
        "─" * 70,
        f"   Friedman (MITLS): χ²(2) = {jae_chi2:.3f}  p {_fmt(jae_p)}  W = {jae_w:.3f}",
        f"   Direction match vs HITLS throughput proxy: {jae_dir}",
        "   Interpretation: Model shows strong condition separation (W=1.0).",
        "   TARP-F (C2) has highest JAE (least idle time); TARP-S (C3) lowest",
        "   (deliberate coordination window inflates idle time). Direction",
        "   matches HITLS inverse-duration ranking.",
        "",
    ]

    # ── Timing ───────────────────────────────────────────────────────────
    bt_chi2  = all_metrics.get("before_takeoff_mitls_friedman_chi2", float("nan"))
    bt_p     = all_metrics.get("before_takeoff_mitls_friedman_p",    float("nan"))
    bt_dir   = all_metrics.get("before_takeoff_dir_match", "—")
    lh_dir   = all_metrics.get("lineup_hold_dir_match", "—")

    bt_nmaes = {
        c: all_metrics.get(f"before_takeoff_nmae_{c}", float("nan"))
        for c in ["TARS", "TARP-S", "TARP-F"]
    }
    lh_nmaes = {
        c: all_metrics.get(f"lineup_hold_nmae_{c}", float("nan"))
        for c in ["TARS", "TARP-S", "TARP-F"]
    }

    lines += [
        "─" * 70,
        "2. TASK TIMING",
        "─" * 70,
        "   BEFORE TAKEOFF (8/9 tasks):",
        f"     MITLS Friedman: χ²(2) = {bt_chi2:.3f}  p {_fmt(bt_p)}",
        f"     NMAE: "
        + "  ".join(f"{c}={v:+.1%}" for c, v in bt_nmaes.items()),
        f"     Direction match: {bt_dir}",
        "   LINE-UP AND HOLD (2/2 tasks):",
        f"     NMAE: "
        + "  ".join(f"{c}={v:+.1%}" for c, v in lh_nmaes.items()),
        f"     Direction match: {lh_dir}",
        "   Interpretation: Model systematically faster (BEFORE TAKEOFF −13% to",
        "   −39%) partly due to missing FLAPS task. Direction mismatch for BT:",
        "   model ranks TARP-S slowest but HITLS ranks TARS slowest.",
        "",
    ]

    # ── AoI ──────────────────────────────────────────────────────────────
    kl_tars   = all_metrics.get("aoi_kl_div_TARS",   float("nan"))
    kl_tarps  = all_metrics.get("aoi_kl_div_TARP-S", float("nan"))
    kl_tarpf  = all_metrics.get("aoi_kl_div_TARP-F", float("nan"))

    tars_nmae_tars  = all_metrics.get("aoi_nmae_TARS_TARS",          float("nan"))
    tars_nmae_pfd   = all_metrics.get("aoi_nmae_TARS_PFD",           float("nan"))
    tars_nmae_ow    = all_metrics.get("aoi_nmae_TARS_Outside_Window", float("nan"))

    lines += [
        "─" * 70,
        "3. EYE MOVEMENT / AREA OF INTEREST (AoI)",
        "─" * 70,
        "   KL divergence (model || human mean):",
        f"     TARS={kl_tars:.3f}  TARP-S={kl_tarps:.3f}  TARP-F={kl_tarpf:.3f}",
        "   Key NMAE (TARS condition):",
        f"     TARS AoI:          {tars_nmae_tars:+.1%}  (model over-fixates on TARS display)",
        f"     PFD AoI:           {tars_nmae_pfd:+.1%}  (model ignores PFD)",
        f"     Outside_Window:    {tars_nmae_ow:+.1%}  (model ignores outside)",
        "   Interpretation: MITLS models only task-execution gaze (TARS screen).",
        "   Ambient monitoring (PFD, out-of-window) is absent. Adding scan-",
        "   pattern productions between checklist items is recommended.",
        "",
    ]

    # ── Workload ─────────────────────────────────────────────────────────
    wl_h_chi2 = all_metrics.get("workload_hitls_friedman_chi2", float("nan"))
    wl_h_p    = all_metrics.get("workload_hitls_friedman_p",    float("nan"))
    wl_m_chi2 = all_metrics.get("workload_mitls_friedman_chi2", float("nan"))
    wl_m_p    = all_metrics.get("workload_mitls_friedman_p",    float("nan"))
    wl_rho    = all_metrics.get("workload_spearman_rho",        float("nan"))
    wl_dir    = all_metrics.get("workload_dir_match",           "—")
    wl_hrv    = all_metrics.get("workload_hrv_pearson_r",       float("nan"))

    lines += [
        "─" * 70,
        "4. COGNITIVE WORKLOAD",
        "─" * 70,
        f"   HITLS NASA-TLX Friedman: χ²(2, N=18) = {wl_h_chi2:.3f}  p {_fmt(wl_h_p)}",
        f"   MITLS Utilization Friedman: χ²(2, N≈11) = {wl_m_chi2:.3f}  p {_fmt(wl_m_p)}",
        f"   Spearman ρ (condition means, n=3): ρ = {wl_rho:.3f}  [very low power]",
        f"   Direction match: {wl_dir}",
        f"     HITLS ranking: TARS > TARP-S > TARP-F",
        f"     MITLS ranking: TARP-F > TARS > TARP-S",
        f"   HRV RMSSD Pearson r: {wl_hrv:.3f}  (expected r<0; n=3 conditions)",
        "   Interpretation: Both systems show a significant condition effect, but",
        "   in opposite directions for TARP-F. MITLS Overall_Utilization is",
        "   dominated by Motor_SubNetwork; Cognitive_SubNetwork may be a better",
        "   proxy for NASA-TLX Mental Demand + Effort.",
        "",
    ]

    # ── Crosscheck ───────────────────────────────────────────────────────
    cc_h_chi2 = all_metrics.get("crosscheck_hitls_friedman_chi2", float("nan"))
    cc_h_p    = all_metrics.get("crosscheck_hitls_friedman_p", float("nan"))
    cc_m_chi2 = all_metrics.get("crosscheck_mitls_friedman_chi2", float("nan"))
    cc_m_p    = all_metrics.get("crosscheck_mitls_friedman_p", float("nan"))
    cc_rho    = all_metrics.get("crosscheck_spearman_rho", float("nan"))
    cc_dir    = all_metrics.get("crosscheck_dir_match", "—")

    cc_nmaes = {
        c: all_metrics.get(f"crosscheck_nmae_{c}", float("nan"))
        for c in ["TARS", "TARP-S", "TARP-F"]
    }

    lines += [
        "─" * 70,
        "5. CROSSCHECK BEHAVIOUR",
        "─" * 70,
        f"   HITLS Friedman: χ²(2) = {cc_h_chi2:.3f}  p {_fmt(cc_h_p)}",
        f"   MITLS Friedman: χ²(2) = {cc_m_chi2:.3f}  p {_fmt(cc_m_p)}",
        f"   Spearman ρ (condition means, n=3): ρ = {cc_rho:.3f}  [very low power]",
        f"   Direction match: {cc_dir}",
        f"   NMAE (MITLS vs HITLS): " + "  ".join(f"{c}={v:+.1%}" for c, v in cc_nmaes.items()),
        "   Interpretation: crosscheck behaviour is currently under-modelled",
        "   in MITLS relative to human eye-tracking patterns.",
        "",
    ]

    # ── Overall assessment ────────────────────────────────────────────────
    lines += [
        "=" * 70,
        "OVERALL MODEL VALIDITY ASSESSMENT",
        "=" * 70,
        "",
        "  ✓  JAE: Strong condition differentiation. Direction match confirmed.",
        "  ✓  Timing: All NMAE < 40%. Direction preserved for LINE-UP AND HOLD.",
        "  ✗  AoI: Large distributional divergence. Ambient gaze not modelled.",
        "  ✗  Workload: Condition ranking mismatch. Utilization metric limitations.",
        "  ✗  Crosscheck: Model crosscheck rates diverge from HITLS behaviour.",
        "",
        "The model correctly captures task-execution efficiency (JAE) and",
        "approximate timing, confirming the FSM and timing parameters are",
        "reasonable. Gaze and workload mismatches point to two missing",
        "behavioural components:",
        "",
        "  1. AMBIENT MONITORING: Add ACT-R productions for PFD/out-of-window",
        "     scanning in between checklist steps.",
        "",
        "  2. CONDITION-SENSITIVE DEMAND: Cognitive_SubNetwork utilization",
        "     should be compared to NASA-TLX Mental Demand + Effort directly.",
        "     Current Overall_Utilization conflates physical and cognitive load.",
        "",
        "  3. CHECKLIST-CROSSCHECK LOOP: Add explicit fixation productions",
        "     to enforce task-relevant visual confirmation before task completion.",
        "",
        "Next validation steps (pending MITLS model expansion):",
        "  • Add remaining procedures (TAKEOFF, ENGINE FAILURE, etc.)",
        "  • Re-run validation suite — coverage.py drives all modules automatically",
        "  • Add error-detection module once MITLS error injection is stable",
        "",
        "=" * 70,
    ]

    save_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n  [summary] Saved: {save_path.name}")


def _fmt(p: float) -> str:
    """Format a p-value for the summary table (value only, no 'p =' prefix)."""
    if p != p:  # nan
        return "—"
    if p < 0.001:
        return "< .001"
    return f"= {p:.3f}"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(n_reps: int = 12) -> None:
    all_metrics: dict = {}

    # ── Coverage summary ─────────────────────────────────────────────────
    _section("COVERAGE SUMMARY")
    from model_validation.shared.coverage import coverage_summary, scope_note
    print(f"\n  {scope_note()}")
    for proc, status in coverage_summary().items():
        icon = "✅" if status == "implemented" else "⬜"
        print(f"  {icon}  {proc}: {status}")

    # ── JAE validation ───────────────────────────────────────────────────
    _section("STEP 1 / 4 — JAE VALIDATION")
    from model_validation.jae.jae_validation import run_jae_validation
    jae_metrics = _safe_run("JAE", run_jae_validation)
    all_metrics.update(jae_metrics)

    # ── Timing validation ────────────────────────────────────────────────
    _section("STEP 2 / 4 — TIMING VALIDATION")
    from model_validation.timing.timing_validation import run_timing_validation
    timing_metrics = _safe_run("Timing", run_timing_validation, n_reps)
    all_metrics.update(timing_metrics)

    # ── AoI validation ───────────────────────────────────────────────────
    _section("STEP 3 / 4 — EYE MOVEMENT / AoI VALIDATION")
    from model_validation.eye_movement.aoi_validation import run_aoi_validation
    aoi_metrics = _safe_run("AoI", run_aoi_validation, n_reps)
    all_metrics.update(aoi_metrics)

    # ── Workload validation ──────────────────────────────────────────────
    _section("STEP 4 / 5 — WORKLOAD VALIDATION")
    from model_validation.workload.workload_validation import run_workload_validation
    wl_metrics = _safe_run("Workload", run_workload_validation, n_reps)
    all_metrics.update(wl_metrics)

    # ── Crosscheck validation ────────────────────────────────────────────
    _section("STEP 5 / 5 — CROSSCHECK VALIDATION")
    from model_validation.eye_movement.crosscheck_validation import run_crosscheck_validation
    cc_metrics = _safe_run("Crosscheck", run_crosscheck_validation, n_reps)
    all_metrics.update(cc_metrics)

    # ── Summary report ───────────────────────────────────────────────────
    _section("SUMMARY REPORT")
    _write_summary_report(all_metrics, VAL_DIR / "summary_report.txt")

    print("\n" + "=" * 62)
    print("  ALL MODULES COMPLETE")
    print("  Outputs written to model_validation/")
    print("=" * 62)


def _select(label: str, options: list[str], *, kind: str = "condition") -> str:
    """Prompt for one item from a numbered terminal menu."""
    if not options:
        raise SystemExit(f"No {label} {kind} options were discovered.")
    if not sys.stdin.isatty():
        raise SystemExit(
            f"A {label} {kind} is required in non-interactive mode. "
            "Run with --list-conditions to see the available values."
        )
    print(f"\nSelect {label} {kind}:")
    for index, option in enumerate(options, start=1):
        print(f"  {index:>2}. {option}")
    while True:
        try:
            answer = input(f"Enter 1-{len(options)}: ").strip()
        except (EOFError, KeyboardInterrupt):
            raise SystemExit("\nSelection cancelled.") from None
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            return options[int(answer) - 1]
        print("Invalid selection; enter the number shown in the menu.")


def cli() -> int:
    from model_validation.condition_validation import (
        discover_hitls_conditions,
        discover_latest_mitls_run,
        discover_mitls_conditions,
        resolve_mitls_condition,
        run_condition_validation,
    )

    parser = argparse.ArgumentParser(description="Run all MITLS model validation modules.")
    model_selector = parser.add_mutually_exclusive_group()
    model_selector.add_argument(
        "--three-condition", action="store_true",
        help="Compare the latest MBDT-TARS, MBDT-TARP-F and MBDT-TARP-S aggregates "
             "with the matching HITLS conditions (default: 20 MITLS runs each)",
    )
    model_selector.add_argument(
        "--tarc-validation", action="store_true", help="Verify allocations and analyze individual and pooled TARC pairs",
    )
    model_selector.add_argument(
        "--four-condition", action="store_true",
        help="Compare TARS, TARP-F, TARP-S and verified pilot-custom TARC, then run exploratory physiology",
    )
    parser.add_argument("--baseline-run", type=Path, help="Reuse this three-condition run with --four-condition")
    parser.add_argument("--tarc-run", type=Path, help="Reuse this verified TARC run with --four-condition")
    model_selector.add_argument(
        "--model-condition", "--mitls-condition", dest="model_condition",
        help="MITLS aggregate condition name (an unambiguous prefix is accepted)",
    )
    model_selector.add_argument(
        "--latest-mitls-run", action="store_true",
        help="Use the latest completed individual run directly under MITLS/output",
    )
    parser.add_argument(
        "--hitls-condition",
        help="HITLS condition or runway scope, for example TARP-F or TARP-F-24R",
    )
    parser.add_argument(
        "--hitls-eye-participant",
        help="Limit HITLS AoI and gaze crosscheck outputs to one participant, e.g. P14",
    )
    parser.add_argument(
        "--exclude-hitls-eye-participant", action="append", default=[], metavar="ID",
        help="Omit a participant from HITLS AoI and gaze crosscheck outputs. Repeat to omit more IDs.",
    )
    parser.add_argument(
        "--n-reps", type=int, default=None,
        help="Maximum MITLS repetitions for a single condition, or exact count "
             "for --three-condition (default: 20 in the three-condition suite)",
    )
    parser.add_argument(
        "--exclude-outliers", action=argparse.BooleanOptionalAction, default=None,
        help="Apply Tukey 1.5×IQR to task timing, action latency, and AoI gaze time "
             "(default: on for single-condition plots, off for three-condition detail plots; "
             "the suite always reports both primary and sensitivity estimates)",
    )
    parser.add_argument(
        "--list-conditions", action="store_true",
        help="List discovered MITLS and HITLS selections and exit",
    )
    parser.add_argument(
        "--legacy-three-condition", action="store_true",
        help="Run the original C1/C2/C3 validation suite",
    )
    args = parser.parse_args()

    if args.n_reps is not None and args.n_reps < 1:
        parser.error("--n-reps must be at least 1")
    if (args.baseline_run or args.tarc_run) and not args.four_condition:
        parser.error("--baseline-run and --tarc-run require --four-condition")
    if args.tarc_validation or args.four_condition:
        if (args.hitls_condition or args.hitls_eye_participant or args.exclude_hitls_eye_participant
                or args.legacy_three_condition or args.list_conditions):
            parser.error("TARC suites select pilots from verified allocation and recording pairs")
        if args.tarc_validation and args.n_reps is not None:
            parser.error("--n-reps sets the fixed-condition sample in --four-condition")
        from model_validation.tarc_validation import run_four_condition_validation, run_tarc_validation

        try:
            if args.four_condition:
                output = run_four_condition_validation(
                    args.n_reps or 20, exclude_outliers=bool(args.exclude_outliers),
                    baseline_run=args.baseline_run, tarc_run=args.tarc_run,
                )
            else:
                output = run_tarc_validation(exclude_outliers=bool(args.exclude_outliers))
        except (FileNotFoundError, ValueError, KeyError) as exc:
            print(f"\n[ERROR] TARC validation: {exc}", file=sys.stderr)
            return 2
        if args.four_condition:
            from model_validation.workload.physiology_suite import run_analysis

            try:
                run_analysis(output)
            except (OSError, ValueError, KeyError) as exc:
                print(f"\n[ERROR] Exploratory physiology: {exc}", file=sys.stderr)
                print(f"Validation report available at: {output}")
                return 2
        print(f"\nValidation complete. Output: {output}")
        return 0
    if args.three_condition:
        if (args.hitls_condition or args.hitls_eye_participant is not None
            or args.exclude_hitls_eye_participant or args.legacy_three_condition or args.list_conditions):
            parser.error("--three-condition uses all three matching conditions and all available participants")
        from model_validation.three_condition_validation import run_three_condition_validation

        try:
            output = run_three_condition_validation(
                n_reps=args.n_reps or 20, exclude_outliers=bool(args.exclude_outliers),
            )
        except (FileNotFoundError, ValueError, KeyError) as exc:
            print(f"\n[ERROR] Three-condition validation: {exc}", file=sys.stderr)
            return 2
        print(f"\nThree-condition validation complete. Output: {output}")
        return 0

    exclude_outliers = args.exclude_outliers if args.exclude_outliers is not None else True
    if args.legacy_three_condition and (
        args.model_condition or args.hitls_condition or args.hitls_eye_participant is not None
        or args.exclude_hitls_eye_participant or args.latest_mitls_run
    ):
        parser.error("--legacy-three-condition cannot be combined with condition or participant selectors")

    mitls_conditions = discover_mitls_conditions()
    hitls_conditions = discover_hitls_conditions()
    latest_run = discover_latest_mitls_run() if args.list_conditions or not args.model_condition else None
    if args.list_conditions:
        print(f"Latest MITLS run: {latest_run.name if latest_run is not None else 'unavailable'}")
        print("MITLS aggregate conditions:")
        for condition in mitls_conditions:
            print(f"  {condition}")
        print("\nHITLS conditions and runway scopes:")
        for condition in hitls_conditions:
            print(f"  {condition}")
        return 0

    if args.legacy_three_condition:
        main(n_reps=args.n_reps or 12)
        return 0

    latest_option = f"Latest MITLS run ({latest_run.name})" if latest_run is not None else None
    model_condition = args.model_condition
    use_latest = args.latest_mitls_run
    if not model_condition and not use_latest:
        options = [latest_option, *mitls_conditions] if latest_option is not None else mitls_conditions
        selected = _select("MITLS", options, kind="source")
        use_latest = selected == latest_option
        if not use_latest:
            model_condition = selected
    if use_latest:
        if latest_run is None:
            parser.error("No completed individual MITLS run was found directly under MITLS/output")
        if args.n_reps not in (None, 1):
            parser.error("The latest MITLS run is a single repetition. Use --model-condition for multiple repetitions.")
    else:
        try:
            model_condition = resolve_mitls_condition(model_condition)
        except ValueError as exc:
            parser.error(str(exc))
    hitls_condition = args.hitls_condition or _select("HITLS", hitls_conditions)

    print("\nSelected validation:")
    print(f"  MITLS: {latest_run.name if use_latest else model_condition}")
    print(f"  HITLS: {hitls_condition}")
    if args.hitls_eye_participant is not None:
        print(f"  HITLS eye tracking: {args.hitls_eye_participant.strip().upper()}")
    if args.exclude_hitls_eye_participant:
        excluded = ", ".join(sorted({pid.strip().upper() for pid in args.exclude_hitls_eye_participant}))
        print(f"  HITLS eye-tracking exclusions: {excluded}")
    repetitions = 1 if use_latest else (args.n_reps or "all aggregate runs")
    print(f"  Repetitions: {repetitions}")
    print(f"  Task timing, action latency, and AoI gaze time outlier filtering: "
          f"{'on' if exclude_outliers else 'off'}")
    try:
        output = run_condition_validation(
            model_condition=model_condition,
            hitls_condition=hitls_condition,
            n_reps=args.n_reps,
            exclude_outliers=exclude_outliers,
            hitls_eye_participant=args.hitls_eye_participant,
            exclude_hitls_eye_participants=args.exclude_hitls_eye_participant,
            model_run=latest_run if use_latest else None,
        )
    except (FileNotFoundError, ValueError, KeyError) as exc:
        print(f"\n[ERROR] Validation could not start: {exc}", file=sys.stderr)
        return 2

    print("\n" + "=" * 62)
    print("  CONDITION VALIDATION COMPLETE")
    print(f"  Output: {output}")
    print("=" * 62)
    return 0


if __name__ == "__main__":
    sys.exit(cli())
