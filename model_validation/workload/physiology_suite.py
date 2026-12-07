"""Build the full exploratory physiology output for a saved validation run."""

import argparse
from pathlib import Path

from model_validation.workload import (
    attention_workload_validation,
    binned_cardiac_validation,
    centered_workload_validation,
    physiology_correlations,
    physiology_lines,
    physiology_validation,
    task_heatmaps,
)


def run_analysis(run: Path) -> None:
    physiology_validation.run_exploration(run)
    attention_workload_validation.run_analysis(run)
    binned_cardiac_validation.run_analysis(run)
    binned_cardiac_validation.run_analysis(run, resolution_sweep=True)
    centered_workload_validation.run_analysis(run)
    physiology_lines.run_analysis(run)
    physiology_correlations.run_analysis(run)
    task_heatmaps.run_analysis(run, refresh_centered=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Existing validation run directory")
    run_analysis(parser.parse_args().run.resolve())
