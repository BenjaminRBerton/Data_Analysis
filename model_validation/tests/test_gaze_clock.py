import csv
import json
import tempfile
import unittest
from pathlib import Path

from model_validation.condition_validation import _aoi_windows
from model_validation.shared.gaze_clock import align_mitls_gaze_clock
from model_validation.shared.gaze_time import gaze_seconds


class GazeClockTest(unittest.TestCase):
    def make_run(self, run: Path, *, gaze_time: float = 5.5) -> Path:
        for folder in ("team-analyzer", "trace_analyzer", "eye_movement"):
            (run / folder).mkdir()
        csv_path = run / "team-analyzer" / "cassandra_converted.csv"
        with csv_path.open("w", newline="") as stream:
            writer = csv.writer(stream, delimiter=";")
            writer.writerow(("timestamp", "agent", "source", "value"))
            writer.writerow((1000, "Aircraft", "paused", "false"))
            for i in range(30):
                writer.writerow((1000 + i / 10, "Cognitive_Model", "production_selected", f"rule-{i}"))
            for time, procedure, task, value in (
                (1000, "BEFORE TAKEOFF", "Takeoff clearance", "CONFIRM"),
                (1000.5, "ENG FAILURE DURING TAKEOFF", "ATC", "CONTACT"),
                (1001, "AFTER TAKEOFF", "LANDING GEAR Handle", "UP"),
            ):
                writer.writerow((time, "TARS Agent", "current_state", json.dumps({
                    "procedure": procedure, "task_object": task, "value": value,
                })))
        (run / "trace_analyzer" / "trace.txt").write_text(
            "".join(f"{5 + i / 10:.1f}\tPROCEDURAL\tPRODUCTION-SELECTED rule-{i}\n" for i in range(30))
            + "5.5\tVISION\tEncoding-complete visual-location9 NIL\n",
            encoding="utf-8",
        )
        (run / "eye_movement" / "results_eye_movement.txt").write_text(
            f'{gaze_time}\tvisual-location9\t350\t990\ttext\t"CURRENT_TASK_OBJECT"\t10\n',
            encoding="utf-8",
        )
        return csv_path

    def test_task_window_moves_to_trace_clock(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            csv_path = self.make_run(run)
            clock = align_mitls_gaze_clock(run)
            self.assertEqual(clock.status, "aligned")
            self.assertAlmostEqual(clock.trace_offset_s, 5.0)
            task = next(w for w in _aoi_windows(csv_path, clock=clock)
                        if w["level"] == "task" and w["task_object"] == "ATC")
            self.assertAlmostEqual(task["start_s"], 5.5)
            self.assertAlmostEqual(task["end_s"], 6.0)
            self.assertAlmostEqual(gaze_seconds(
                [(5.5, 6.0, "TARS")], task["start_s"], task["end_s"],
            )["TARS"], 0.5)

    def test_rejects_gaze_on_different_clock(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            self.make_run(run, gaze_time=0.5)
            clock = align_mitls_gaze_clock(run)
            self.assertEqual(clock.status, "unaligned")
            self.assertIsNone(clock.trace_offset_s)
            self.assertEqual(clock.gaze_encodings_matched, 0)
