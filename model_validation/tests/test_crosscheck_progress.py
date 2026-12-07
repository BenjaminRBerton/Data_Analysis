"""Check crosscheck progress eligibility and per-unit weighting."""

import unittest

import pandas as pd

from model_validation.crosscheck_progress import _bin_task_outcomes, _summarize_progress


class CrosscheckProgressTest(unittest.TestCase):
    def test_only_assessable_tasks_inside_the_observed_window_are_binned(self):
        task_times = [4.9, 5.0, 6.0, 7.0, 14.9, 15.0, 15.1]
        tasks = pd.DataFrame({
            "source": "HITLS", "observation_id": "P01", "scenario": "trial",
            "task_start_s": task_times, "gaze_crosschecked": [True, False, True, None, True, True, False],
        })
        windows = tasks[["source", "observation_id", "scenario"]].iloc[:1].assign(
            scenario_start_s=5.0, scenario_end_s=15.0,
        )
        result = _bin_task_outcomes(tasks, windows)
        self.assertEqual(result["bin"].tolist(), [0, 1, 9])
        self.assertEqual(result["hit"].tolist(), [0, 1, 1])

    def test_each_pilot_has_the_same_weight_even_with_different_task_counts(self):
        tasks = pd.DataFrame({
            "condition": "TARS", "source": "HITLS", "bin": 0,
            "observation_id": ["P01", "P01", "P01", "P02"], "hit": [1, 1, 1, 0],
        })
        summary = _summarize_progress(tasks)
        first = summary.query('condition == "TARS" and source == "HITLS" and start_pct == 0').iloc[0]
        self.assertEqual(first["mean_rate_pct"], 50)
        self.assertEqual(first["hits"], 3)
        self.assertEqual(first["misses"], 1)
        self.assertEqual(first["n_units"], 2)
