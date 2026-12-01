"""Regression checks for withdrawn samples, paired jaw commands and report interpretation."""

import csv
import gzip
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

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

    def test_right_grasp_alignment_preserves_recorded_lift_and_left_hand(self):
        tag = np.eye(4)
        tag[:3, :3] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
        original = load_targets(self.timeline, self.fixture, tag, 25)
        fixture = dict(
            self.fixture,
            right_grasp_alignment={
                "time_and_tag_xyz_m": [
                    [0, 0, 0, 0],
                    [20, 0.01, 0, 0],
                    [26, 0.01, 0, 0],
                    [30, 0, 0, 0],
                ]
            },
            right_opening_offset_deg=2.8,
            approach_roll_deg={"right": 12},
        )
        t, x, rot, jaws, _ = load_targets(self.timeline, fixture, tag, 25)
        np.testing.assert_array_equal(t, original[0])
        np.testing.assert_array_equal(x[:, 0], original[1][:, 0])
        np.testing.assert_array_equal(rot[:, 0], original[2][:, 0])
        np.testing.assert_array_equal(jaws[:, :2], original[3][:, :2])
        carry = (t >= 20) & (t <= 26)
        offset = x[carry, 1] - original[1][carry, 1]
        np.testing.assert_allclose(
            offset, np.broadcast_to([0, 0.01, 0], offset.shape), atol=1e-12
        )
        np.testing.assert_allclose(x[t >= 30], original[1][t >= 30])
        # The fixed orientation offset preserves relative world-frame wrist rotation.
        base_r = Rotation.from_quat(original[2][:, 1])
        new_r = Rotation.from_quat(rot[:, 1])
        residual = (base_r[1:] * base_r[:-1].inv()) * (
            new_r[1:] * new_r[:-1].inv()
        ).inv()
        np.testing.assert_allclose(residual.magnitude(), 0, atol=1e-12)
        jaw_delta = np.rad2deg(jaws[:, 2:] - original[3][:, 2:])
        np.testing.assert_allclose(
            jaw_delta, np.broadcast_to([2.8, -2.8], jaw_delta.shape)
        )

    def test_invalid_grasp_registration_is_rejected(self):
        for knots in ([[0, 0, 0, 0], [0, 0, 0, 0]], [[0, 0.01, 0, 0], [10, 0, 0, 0]]):
            fixture = dict(
                self.fixture, right_grasp_alignment={"time_and_tag_xyz_m": knots}
            )
            with self.assertRaisesRegex(ValueError, "Right grasp alignment"):
                load_targets(self.timeline, fixture, np.eye(4), 25)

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
