"""Test two-hand relative motion at a repeatable virtual placement using the replay IK."""
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

from model import build
from retarget import load_targets, pose_and_range_checks, solve_plan


class KinematicScreen:
    def __init__(self, hunter_dir, fixture_path):
        fixture_bytes = fixture_path.read_bytes()
        self.fixture = json.loads(fixture_bytes)
        self.fixture_sha256 = hashlib.sha256(fixture_bytes).hexdigest()
        self.tag = np.eye(4)
        self.tag[:3, :3] = Rotation.from_euler("z", self.fixture["sim_tag_yaw_rad"]).as_matrix()
        self.tag[:3, 3] = self.fixture["sim_tag_xyz_m"]
        with tempfile.TemporaryDirectory() as directory:
            self.model = build(hunter_dir, self.fixture, Path(directory) / "model.xml")

    def check(self, path, timeline, *, translation_m=None):
        # Start every recording at the same left-hand anchor with the fixture's approach axes.
        # Keep measured hand separation and relative wrist rotation. Drop bottle-specific corrections.
        fixture = dict(self.fixture, reference_time_s=float(timeline[0][0]))
        for key in ("position_reference_time_s", "orientation_reference_time_s", "right_grasp_alignment",
                    "right_opening_offset_deg", "approach_roll_deg"):
            fixture.pop(key, None)
        tag = self.tag.copy()
        if translation_m is not None:
            tag[:3, 3] += translation_m
        t, xyz, rot, jaws, _ = load_targets(path, fixture, tag, 25, timeline=timeline)
        arms, cmds, errors = solve_plan(self.model, t, xyz, rot)
        ik, in_range = pose_and_range_checks(self.model, arms, cmds, jaws, errors)
        good = ik & in_range
        edges = np.flatnonzero(np.diff(np.r_[False, good, False].astype(int)))
        start, end = max(zip(edges[::2], edges[1::2]), key=lambda pair: pair[1]-pair[0], default=(0, 0))
        longest = end-start
        return dict(reference_clip_start_s=round(float(t[start]), 6) if longest else "",
                    reference_clip_end_s=round(float(t[end-1]), 6) if longest else "",
                    reference_usable_waypoints=int(good.sum()), reference_longest_usable_waypoints=int(longest),
                    reference_ik="passed" if good.all() else "needs_revision", reference_waypoints=len(t),
                    reference_ik_failures=int((~ik).sum()), reference_range_failures=int((~in_range).sum()),
                    reference_fixture_sha256=self.fixture_sha256,
                    first_reference_failure_s="" if good.all() else round(float(t[np.flatnonzero(~good)[0]]), 6))
