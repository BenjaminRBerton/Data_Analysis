"""Exercise blink-onset counting and coverage in matched task windows."""

import unittest

import numpy as np
import pandas as pd

from model_validation.workload.physiology_validation import _collapse_blinks, _human_blinks


class BlinkRateTest(unittest.TestCase):
    def test_blink_onset_counts_once_across_a_task_boundary(self):
        times = np.linspace(0, 4, 81)
        blink_id = np.where((times >= 1.9) & (times < 2.2), 10, 0)
        windows = pd.DataFrame([
            ("first", 0.0, 2.0), ("second", 2.0, 4.0),
        ], columns=["task_object", "window_start_s", "window_end_s"]).assign(
            level="task", participant="P01", procedure="TEST", task_value="",
        )
        rows = list(_human_blinks(windows, {
            "ts": times, "t0_abs": 0.0, "blink_id": blink_id,
            "blink_observed": np.ones(times.size, dtype=bool),
        }))
        self.assertEqual([row["blink_count"] for row in rows], [1, 0])
        self.assertEqual([row["blink_monitored_s"] for row in rows], [2.0, 2.0])

    def test_missing_blink_states_do_not_count_as_zero_blinks(self):
        times = np.linspace(0, 2, 41)
        windows = pd.DataFrame({
            "task_object": ["task"], "window_start_s": [0.0], "window_end_s": [2.0],
            "level": ["task"], "participant": ["P01"], "procedure": ["TEST"], "task_value": [""],
        })
        rows = list(_human_blinks(windows, {
            "ts": times, "t0_abs": 0.0, "blink_id": np.zeros(times.size, dtype=int),
            "blink_observed": times < 0.5,
        }))
        self.assertEqual(rows, [])

    def test_repeats_within_a_pilot_are_weighted_by_monitored_time(self):
        frame = pd.DataFrame({
            "condition": "TARS", "procedure": "TEST", "task_object": "task", "task_value": "",
            "unit_id": ["P01", "P01", "P02"], "blink_count": [1, 0, 0], "blink_monitored_s": [1., 3., 2.],
        })
        row = _collapse_blinks(frame).iloc[0]
        self.assertEqual(row["blink_rate_per_min_mean"], 7.5)
        self.assertEqual(row["blink_rate_per_min_n"], 2)
        self.assertEqual(row["blink_count"], 1)
        self.assertEqual(row["blink_monitored_s"], 6)
