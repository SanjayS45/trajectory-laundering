"""Regression checks for withdrawn samples, paired jaw commands and report interpretation."""

import csv
import gzip
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from cohort_status import summarize
from replay import DEMO
from retarget import load_targets


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.fixture = json.loads((DEMO / "fixture.json").read_text())
        self.timeline = DEMO / (self.fixture["recording"] + ".csv.gz")

    def test_one_common_placement_for_both_hands(self):
        a = np.eye(4)
        b = a.copy()
        b[:3, 3] = [0.10, -0.13, 0.08]
        t, x, r, j, missing = load_targets(self.timeline, self.fixture, a, 25)
        t2, x2, r2, j2, _ = load_targets(self.timeline, self.fixture, b, 25)
        np.testing.assert_allclose(x2 - x, np.broadcast_to(b[:3, 3], x.shape))
        np.testing.assert_allclose(r, r2)
        np.testing.assert_allclose(j, j2)
        np.testing.assert_allclose(t, t2)
        self.assertEqual(missing, {"left": 1, "right": 1})
        # Differential and common motor modes both vary on both physical grippers.
        for a, b in [(0, 1), (2, 3)]:
            self.assertGreater(np.ptp(j[:, a] + j[:, b]), 0.1)
            self.assertGreater(np.ptp(j[:, a] - j[:, b]), 0.1)

    def test_withheld_positions_stop_full_recording(self):
        with gzip.open(self.timeline, "rt") as f:
            reader = csv.DictReader(f)
            rows = [next(reader) for _ in range(6)]
        rows[2]["left_candidate_floor_x_m"] = ""
        rows[2]["left_position_status"] = "review"
        fixture = dict(self.fixture, reference_time_s=0, position_reference_time_s=0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "timeline.csv"
            with path.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            with self.assertRaisesRegex(ValueError, "Unresolved pose"):
                load_targets(path, fixture, np.eye(4), 25)

    def test_clearance_pass_and_contact_failure_are_distinct(self):
        rows = list(
            summarize(
                DEMO.parent / "full-cohort/recordings.csv", [DEMO, DEMO / "clearance"]
            )
        )
        chosen = next(r for r in rows if r["session"] == self.fixture["recording"])
        self.assertEqual(
            chosen["clearance_motion_screen"], "passes simulated motion checks"
        )
        self.assertEqual(
            chosen["bottle_contact_motion_screen"], "simulation flags for review"
        )
        self.assertEqual(chosen["hardware_replay"], "untested")


if __name__ == "__main__":
    unittest.main()
