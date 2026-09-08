import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from model_validation.workload.workload_validation import (
    _build_subnetwork_subscale_correlation_matrix,
    _build_subnetwork_subscale_correlation_rows,
)


class WorkloadValidationCorrelationTests(unittest.TestCase):
    def test_build_subnetwork_subscale_correlation_rows(self):
        tlx_df = pd.DataFrame(
            [
                {"condition": "TARS", "mental_demand": 80, "effort": 70, "temporal_demand": 60, "physical_demand": 20},
                {"condition": "TARP-S", "mental_demand": 60, "effort": 50, "temporal_demand": 50, "physical_demand": 30},
                {"condition": "TARP-F", "mental_demand": 40, "effort": 30, "temporal_demand": 40, "physical_demand": 40},
            ]
        )
        mitls = {
            "TARS": {"Cognitive": [0.20], "Perceptual": [0.10], "Motor": [0.40]},
            "TARP-S": {"Cognitive": [0.15], "Perceptual": [0.20], "Motor": [0.30]},
            "TARP-F": {"Cognitive": [0.10], "Perceptual": [0.30], "Motor": [0.20]},
        }

        rows = _build_subnetwork_subscale_correlation_rows(tlx_df, mitls)

        self.assertEqual(len(rows), 15)
        self.assertEqual(rows[0]["subnetwork"], "Cognitive")
        self.assertEqual(rows[0]["tlx_subscale"], "mental_demand")
        self.assertIn("spearman_rho", rows[0])
        self.assertIn("direction_match", rows[0])

        expected_pairs = {
            ("Cognitive", "mental_demand"),
            ("Cognitive", "temporal_demand"),
            ("Cognitive", "effort"),
            ("Cognitive", "physical_demand"),
            ("Cognitive", "frustration"),
            ("Perceptual", "mental_demand"),
            ("Perceptual", "temporal_demand"),
            ("Perceptual", "effort"),
            ("Perceptual", "physical_demand"),
            ("Perceptual", "frustration"),
            ("Motor", "mental_demand"),
            ("Motor", "temporal_demand"),
            ("Motor", "effort"),
            ("Motor", "physical_demand"),
            ("Motor", "frustration"),
        }
        actual_pairs = {(row["subnetwork"], row["tlx_subscale"]) for row in rows}
        self.assertEqual(actual_pairs, expected_pairs)

    def test_build_subnetwork_subscale_correlation_matrix(self):
        rows = [
            {
                "subnetwork": "Cognitive",
                "tlx_subscale": "mental_demand",
                "spearman_rho": 1.0,
                "tlx_label": "Mental Demand",
            },
            {
                "subnetwork": "Perceptual",
                "tlx_subscale": "mental_demand",
                "spearman_rho": -1.0,
                "tlx_label": "Mental Demand",
            },
            {
                "subnetwork": "Motor",
                "tlx_subscale": "physical_demand",
                "spearman_rho": 0.5,
                "tlx_label": "Physical Demand",
            },
        ]

        matrix = _build_subnetwork_subscale_correlation_matrix(rows)
        self.assertEqual(matrix.loc["Cognitive", "Mental Demand"], 1.0)
        self.assertEqual(matrix.loc["Perceptual", "Mental Demand"], -1.0)
        self.assertEqual(matrix.loc["Motor", "Physical Demand"], 0.5)
        self.assertTrue(pd.isna(matrix.loc["Motor", "Mental Demand"]))
        self.assertTrue(pd.isna(matrix.loc["Cognitive", "Physical Demand"]))


if __name__ == "__main__":
    unittest.main()
