import unittest

import pandas as pd

from model_validation.condition_validation import _align_timing_events
from model_validation.tarc_validation import _align_to_pilot_endpoint, _audit_roles, _counts, _normalize_delay
from model_validation.three_condition_analysis import CELL_KEYS, _pair_custom_condition


class TarcValidationTests(unittest.TestCase):
    def test_model_ends_at_same_occurrence_of_the_pilot_endpoint(self):
        def event(time, procedure, task, value=""):
            return dict(timestamp=time, procedure=procedure, task_object=task, value=value)

        start = event(0, "BEFORE TAKEOFF", "Takeoff clearance")
        middle = event(5, "DECLARE PANPAN", "Checklist")
        target = event(2, "DECLARE PANPAN", "ATC", "READBACK")
        repeated = event(8, "DECLARE PANPAN", "ATC", "READBACK")
        human = _align_timing_events(
            [start, target, middle, repeated, dict(repeated, timestamp=9)], allow_partial=True,
        )
        self.assertEqual(human[-1]["timestamp"], 8)

        model = [start, target, dict(target, timestamp=3), middle,
                 dict(repeated, value="readback ", timestamp=10),
                 event(12, "AFTER TAKEOFF", "LANDING GEAR Handle", "UP")]
        self.assertEqual(_align_to_pilot_endpoint(human, model), model[:5])
        self.assertEqual(_align_to_pilot_endpoint(human, model[:4]), [])

    def test_roles_match_but_changed_automation_delay_fails(self):
        expected = {("before takeoff", "flaps", "set for takeoff"):
                    {(("supporter", "performer"), (_normalize_delay("0"), _normalize_delay("3")))}}
        observed = dict(procedure="BEFORE TAKEOFF", task_object="Flaps", value="Set for Takeoff",
                        human_role="supporter", autonomy_role="performer",
                        delay_before_action=0.0, delay_after_action=1.0)
        unmatched = _audit_roles([observed], expected)
        self.assertEqual(unmatched[0]["status"], "delay_mismatch")
        self.assertEqual(_counts(unmatched)[1], 1)
        observed["delay_after_action"] = 3.0
        self.assertEqual(_audit_roles([observed], expected)[0]["status"], "matched")

    def test_model_replications_are_averaged_before_matching_pilots(self):
        defaults = dict.fromkeys(CELL_KEYS, "")
        defaults.update(domain="task_timing", task_object="flaps")
        rows = [
            ("MITLS", "run1", 5, 1), ("MITLS", "run2", 15, 9), ("HITLS", "P02", 12, 1),
            ("MITLS", "run3", 3, 1), ("HITLS", "P04", 7, 1),
        ]
        units = pd.DataFrame([
            dict(defaults, condition="TARC", side=side, unit_id=unit, value=value, occurrences=count)
            for side, unit, value, count in rows
        ])
        paired = _pair_custom_condition(units, {"TARC": {"model_pilot_pairs": {
            "run1": "P02", "run2": "P02", "run3": "P03",
        }}})
        self.assertEqual(set(paired["unit_id"]), {"P02"})
        self.assertEqual(paired.set_index("side").loc["MITLS", "value"], 10)
