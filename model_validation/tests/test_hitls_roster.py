"""Test the shared HITLS roster against small report and recording fixtures."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from model_validation.condition_validation import _load_hitls_participants


class HitlsRosterTest(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.root = Path(directory)
        self.enterContext(patch("model_validation.condition_validation.HITLS", self.root))

    def write(self, relative_path, content=""):
        path = self.root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    def write_report(self, participant, **conditions):
        self.write(
            f"{participant}/cleaned/{participant}_time_perf_report.txt",
            json.dumps({
                "participant": participant,
                "conditions": {key: {"scenario_files": [value]} for key, value in conditions.items()},
            }),
        )

    def test_recovered_csvs_add_omitted_participants_and_replace_legacy_names(self):
        self.write_report("P08", TARS="scenario_03_TARS_24L_flaps_ingescape.csv")
        self.write_report("P20", **{"TARP-F": "scenario_05_TARP-F_ingescape.csv"})
        p08 = "scenario_02_TARP-F_24L_alt_ingescape.csv"
        p20 = "scenario_07_TARP-F_alt_24L_ingescape.csv"
        self.write(f"P08/scenarios/{p08}")
        self.write(f"P20/scenarios/{p20}")
        self.assertEqual(
            {row["participant"]: row["scenario_files"] for row in _load_hitls_participants("TARP-F-24L")},
            {"P08": [p08], "P20": [p20]},
        )

    def test_tars_backup_adds_base_roster_participant_without_runway_claim(self):
        self.write_report("P08", TARS="scenario_03_TARS_24L_flaps_ingescape.csv")
        self.write("P15/P15_ingescape_backup_1.log")
        base_roster = {row["participant"]: row["scenario_files"] for row in _load_hitls_participants("TARS")}
        self.assertEqual(base_roster["P15"], [])
        self.assertEqual([row["participant"] for row in _load_hitls_participants("TARS-24L")], ["P08"])
