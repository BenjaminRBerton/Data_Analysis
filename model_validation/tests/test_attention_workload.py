import unittest

import numpy as np
import pandas as pd

from model_validation.workload.attention_workload_validation import (
    _aoi_switches, _cardiac_means, _gaze_rows, _human_fixation_events,
)


class AttentionWorkloadTests(unittest.TestCase):
    def test_switches_require_contiguous_named_aois(self):
        intervals = [
            (0, 1, "PFD"), (1, 2, "ND"), (2, 3, "no_intersection"),
            (3, 4, "PFD"), (4.1, 5, "ND"), (5, 6, "ND"), (6, 7, "TARS"),
        ]
        np.testing.assert_array_equal(_aoi_switches(intervals), [1, 6])

    def test_fixation_onset_and_duration_with_missing_samples(self):
        data = {
            "t0_abs": 10,
            "ts": np.array([0, .02, .04, .06, .08, .10, .12, .30, .32, .34]),
            "fixation_id": np.array([9, 9, 0, 1, 1, 2, 0, 2, 0, 3]),
            "fixation_observed": np.array([True, True, True, True, True, True, False, True, True, True]),
        }
        onsets, duration, left, right = _human_fixation_events(data)
        np.testing.assert_allclose(onsets, [10.06, 10.10, 10.34])
        np.testing.assert_allclose(duration, [.04, np.nan, np.nan], equal_nan=True)
        self.assertAlmostEqual(sum(right - left), .14)

    def test_task_assigns_events_at_boundary_to_the_next_task(self):
        windows = pd.DataFrame([
            dict(level="task", procedure="TAKEOFF", task_object=task, task_value="", task_order=order,
                 observation_id="recording", window_start_s=start, window_end_s=end)
            for order, (task, start, end) in enumerate([("first", 0, 2), ("next", 2, 4)])
        ])
        events = (np.array([2.0]), np.array([.5]), np.array([0]), np.array([4]))
        first, second = _gaze_rows(windows, "pilot", [(0, 2, "PFD"), (2, 4, "ND")], events,
                                  {("TAKEOFF", "first", ""): {"PFD"}})
        self.assertEqual((first["switch_count"], second["switch_count"]), (0, 1))
        self.assertEqual((first["fixation_count"], second["fixation_count"]), (0, 1))
        self.assertEqual(first["target_dwell_s"], 2)
        self.assertNotIn("target_dwell_s", second)

    def test_heart_rate_uses_one_reference_per_pilot_across_conditions(self):
        observations, cells = _cardiac_means([
            dict(unit_id="P1", condition="TARS", procedure="TAKEOFF", heart_rate_bpm=70),
            dict(unit_id="P1", condition="TARP-F", procedure="TAKEOFF", heart_rate_bpm=80),
            dict(unit_id="P2", condition="TARS", procedure="TAKEOFF", heart_rate_bpm=90),
        ])
        np.testing.assert_allclose(observations["reference_bpm"], [75, 75, np.nan])
        tars = cells.loc[cells["condition"].eq("TARS")].iloc[0]
        self.assertEqual(tars.heart_rate_change_bpm_n, 1)
        self.assertEqual(tars.heart_rate_change_bpm_mean, -5)
