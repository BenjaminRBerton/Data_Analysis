"""Exercise observed HITLS scenario boundaries in timing exports."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from model_validation.condition_validation import _timing_rows


def event(timestamp, procedure, task, value):
    return {"timestamp": timestamp, "procedure": procedure, "task_object": task, "value": value}


class ObservedScenarioEndpointTest(unittest.TestCase):
    def test_early_tarc_pair_plots_observed_procedures_without_gear_up(self):
        start = event(0, "BEFORE TAKEOFF", "Takeoff clearance", "CONFIRM")
        panpan = event(10, "DECLARE PANPAN", "ATC", "REQUEST")
        stop = event(15, "DECLARE PANPAN", "ATC", "READBACK")
        model_panpan = dict(panpan, timestamp=12)
        model_stop = dict(stop, timestamp=20)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            scenario = root / "P04" / "scenarios" / "trial.csv"
            scenario.parent.mkdir(parents=True)
            scenario.touch()
            plot_rows, human_rows, model_rows = [], [], []
            with patch("model_validation.condition_validation.HITLS", root), patch(
                "model_validation.condition_validation._current_state_events",
                return_value=[start, panpan, stop],
            ):
                rows = _timing_rows(
                    [root / "run"], [{"participant": "P04", "scenario_files": ["trial.csv"]}],
                    hitls_scope="TARC", use_observed_scenario_end=True,
                    model_alignment_overrides={"run": [start, model_panpan, model_stop]},
                    observations=human_rows, model_observations=model_rows,
                    observed_procedure_rows=plot_rows,
                )
        self.assertEqual(len(rows), 3)
        self.assertEqual(human_rows[0]["DECLARE PANPAN"], 5)
        self.assertEqual(model_rows[0]["DECLARE PANPAN"], 8)
        self.assertIsNone(human_rows[0]["AFTER TAKEOFF"])
        self.assertIsNone(model_rows[0]["AFTER TAKEOFF"])
        self.assertEqual(
            [(row["metric"], row["model_mean"], row["hitls_mean"]) for row in plot_rows],
            [("BEFORE TAKEOFF elapsed time (s)", 12, 10), ("DECLARE PANPAN\n(to shared endpoint)", 8, 5)],
        )

    def test_fixed_condition_retains_completed_procedures_before_last_onset(self):
        start = event(0, "BEFORE TAKEOFF", "Takeoff clearance", "CONFIRM")
        checklist = event(10, "AFTER TAKEOFF", "Checklist", "ORDER START")
        last = event(15, "AFTER TAKEOFF", "GEN Switch", "OFF")
        gear = event(12, "AFTER TAKEOFF", "LANDING GEAR Handle", "UP")
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for pid in ("P03", "P05"):
                scenario = root / pid / "scenarios" / "trial.csv"
                scenario.parent.mkdir(parents=True)
                scenario.touch()
            participants = [
                {"participant": pid, "scenario_files": ["trial.csv"]} for pid in ("P03", "P05")
            ]
            observations = []
            with patch("model_validation.condition_validation.HITLS", root), patch(
                "model_validation.condition_validation._current_state_events",
                side_effect=[[start, checklist, last], [start, checklist, gear, last]],
            ):
                _timing_rows(
                    [], participants, hitls_scope="TARS", observations=observations,
                    use_observed_scenario_end=True,
                )

        partial, complete = observations
        self.assertEqual(partial["endpoint"], "last_recorded_task")
        self.assertEqual(partial["endpoint_task"], "GEN Switch")
        self.assertEqual(partial["aligned_scenario"], 15)
        self.assertEqual(partial["BEFORE TAKEOFF"], 10)
        self.assertIsNone(partial["AFTER TAKEOFF"])
        self.assertEqual(complete["endpoint"], "gear_handle_up")
        self.assertEqual(complete["aligned_scenario"], 12)
        self.assertEqual(complete["AFTER TAKEOFF"], 2)
