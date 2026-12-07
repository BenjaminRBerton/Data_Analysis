import unittest

import pandas as pd

from model_validation.workload.binned_cardiac_validation import _matched_changes, _procedure_bins


class BinnedCardiacTests(unittest.TestCase):
    def test_bins_start_at_onset_and_stop_at_interruption(self):
        windows = pd.DataFrame([
            dict(observation_id="run", participant="pilot", level="task", procedure="TAKEOFF",
                 window_start_s=start, window_end_s=end)
            for start, end in [(10, 32), (32, 71), (75, 150)]
        ])
        bins = _procedure_bins(windows, 30)
        self.assertEqual(bins["bin_start_s"].tolist(), [0, 30])
        self.assertEqual(bins["window_end_s"].tolist(), [40, 70])

    def test_changes_require_same_observation_in_both_adjacent_bins(self):
        def observations(metric, values):
            return pd.DataFrame([
                dict(condition="TARS", procedure="TAKEOFF", unit_id=unit, observation_id=unit,
                     bin_start_s=start, bin_end_s=start + 30, **{metric: value})
                for unit, start, value in values
            ])

        model = observations("utilization_pct", [("A", 0, 10), ("A", 30, 15), ("B", 0, 30)])
        human = observations("rmssd_ms", [("P1", 0, 20), ("P1", 30, 15), ("P2", 30, 30)])
        changes = _matched_changes(model, human, "rmssd_ms").iloc[0]
        self.assertEqual(changes["bin_start_s"], 30)
        self.assertEqual(changes["utilization_pct_mean"], 5)
        self.assertEqual(changes["rmssd_ms_mean"], -5)
        self.assertEqual(changes["rmssd_ms_n"], 1)
