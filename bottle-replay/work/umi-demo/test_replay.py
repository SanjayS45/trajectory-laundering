"""Regression checks for withdrawn samples, paired jaw commands and report interpretation."""

import csv
import gzip
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from cohort_status import index_runs, summarize
from replay import DEMO
from retarget import load_targets, pose_and_range_checks
from retarget_inputs import read_timeline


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

    def test_either_arm_or_jaw_can_fail_the_reference_screen(self):
        class Model:
            actuator_ctrlrange = np.tile([-1., 1.], (18, 1))

        from types import SimpleNamespace
        arms = [SimpleNamespace(act=list(range(7)), jaws=[14, 15]),
                SimpleNamespace(act=list(range(7, 14)), jaws=[16, 17])]
        errors = np.zeros((4, 2, 2))
        errors[1, 0, 0] = .011
        errors[2, 1, 1] = np.deg2rad(9)
        jaws = np.zeros((4, 4))
        jaws[3, 3] = 1.1
        pose, ranges = pose_and_range_checks(Model(), arms, np.zeros((4, 14)), jaws, errors)
        self.assertEqual(pose.tolist(), [True, False, False, True])
        self.assertEqual(ranges.tolist(), [True, True, True, False])

    @unittest.skipUnless(os.environ.get("HUNTER_DIR"), "requires Hunter's mounted gripper model")
    def test_mounted_model_accepts_reachable_motion_and_flags_unreachable_target(self):
        from kinematic_screen import KinematicScreen

        screen = KinematicScreen(Path(os.environ["HUNTER_DIR"]), DEMO / "fixture.json")
        t, hands = read_timeline(self.timeline)
        # A short prefix is a regression fixture. Cohort classification always uses the whole path.
        keep = t < .5
        for hand in hands.values():
            hand.xyz = hand.xyz[keep].copy()
            hand.quat = hand.quat[keep]
            hand.encoders = hand.encoders[keep]
            hand.has_encoders = hand.has_encoders[keep]
        timeline = t[keep], hands
        reachable = screen.check(self.timeline, timeline)
        self.assertEqual(reachable["reference_ik"], "passed")
        hands["right"].xyz[:, 0] += 5.0
        unreachable = screen.check(self.timeline, timeline)
        self.assertEqual(unreachable["reference_ik_failures"], unreachable["reference_waypoints"])

    def test_clean_source_and_task_ik_do_not_override_motion_or_driver_failures(self):
        recordings = DEMO.parent / "full-cohort/recordings.csv"
        run = DEMO.parent / "Recorded cap alignment/late-mid"
        driver = DEMO.parent / "UMI driver bridge/bench-runs.json"
        results = list(summarize(recordings, [run, DEMO / "clearance"], [DEMO], driver_reports=[driver]))
        bottle = next(r for r in results if r["session"] == self.fixture["recording"])
        self.assertEqual(bottle["full_path_input"], "passed")
        self.assertEqual(bottle["task_ik_and_range"], "passed")
        self.assertEqual(bottle["retargeting_status"], "revise_tested_task_mapping")
        self.assertEqual(bottle["task_driver_limits"], "needs_revision")
        self.assertEqual(bottle["task_motion_flagged_waypoints"], 75)
        self.assertTrue(any(r["retargeting_status"] == "source_untested" for r in results))
        self.assertTrue(any(r["retargeting_status"] == "source_blocked" for r in results))
        self.assertEqual({r["hardware_replay"] for r in results}, {"untested"})

    def test_driver_evidence_must_match_commands(self):
        driver = json.loads((DEMO.parent / "UMI driver bridge/bench-runs.json").read_text())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "wrong.json"
            path.write_text(json.dumps(dict(driver, command_sha256="different")))
            with self.assertRaisesRegex(ValueError, "does not match"):
                index_runs([DEMO.parent / "Recorded cap alignment/late-mid"], [path])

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
