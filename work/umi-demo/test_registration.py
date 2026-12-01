"""Check the camera convention, metric scale and rejection of unusable frame data."""

import json
import unittest
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from table_tag import register, rigid


DEMO = Path(__file__).resolve().parents[2] / "outputs/UMI mounted demo"


class RegistrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.image = cv2.imread(str(DEMO / "head-camera.png"))
        cls.cfg = json.loads((DEMO / "sim-camera.json").read_text())

    def test_rgb_fixture_recovers_known_pose(self):
        expected = json.loads((DEMO / "fixture.json").read_text())["sim_tag_xyz_m"]
        t = rigid(register(self.image, self.cfg)["T_base_tag"])
        self.assertLess(np.linalg.norm(t[:3, 3] - expected), 0.01)
        self.assertGreater(t[2, 2], 0.99)

    def test_motion_of_base_reference_transforms_tag(self):
        original = rigid(register(self.image, self.cfg)["T_base_tag"])
        move = np.eye(4)
        move[:3, :3] = Rotation.from_euler("z", 17, degrees=True).as_matrix()
        move[:3, 3] = [0.08, -0.03, 0.10]
        cfg = dict(
            self.cfg,
            T_base_mount=move,
            T_mount_from_camera=self.cfg["T_base_camera_optical"],
        )
        del cfg["T_base_camera_optical"]
        actual = register(self.image, cfg)["T_base_tag"]
        np.testing.assert_allclose(actual, move @ original, atol=1e-7)

    def test_wrong_marker_missing_marker_and_resolution_fail(self):
        for frame, cfg in [
            (self.image, dict(self.cfg, id=24)),
            (np.zeros_like(self.image), self.cfg),
            (self.image[::2, ::2], self.cfg),
        ]:
            with self.assertRaises(ValueError):
                register(frame, cfg)

    def test_reflection_rejected(self):
        with self.assertRaises(ValueError):
            rigid(np.diag([-1, 1, 1, 1]))


if __name__ == "__main__":
    unittest.main()
