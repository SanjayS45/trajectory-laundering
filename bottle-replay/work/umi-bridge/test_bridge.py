import json
import hashlib
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock

import numpy as np

from bridge import JOINTS, LIFT, Plan, ReplayBridge, jaw_targets
from lab_session import ZiRequests, play_on_session

RUN = Path(__file__).resolve().parents[2] / "outputs/Recorded cap alignment/late-mid"


class BridgeTests(unittest.TestCase):
    def test_signed_two_finger_conversion(self):
        desired = np.array([[[6., -11.], [14., 5.]]])
        opening, shear = desired[:, :, 0], desired[:, :, 1]
        cad = np.stack([shear - (45.60-opening), shear + (45.60-opening)], axis=-1)
        np.testing.assert_allclose(jaw_targets(np.deg2rad(cad)), desired)

    def test_recording_rejected_for_lab(self):
        plan = Plan.load(RUN)
        with self.assertRaisesRegex(ValueError, "measured lab registration"):
            plan.require_lab_run()
        q, grip = plan.sample(plan.time[-1])
        np.testing.assert_allclose(q, plan.joints[-1])
        np.testing.assert_allclose(grip, plan.grip[-1])

    def test_review_matches_each_clock(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            digest = hashlib.sha256(b"test motor commands").hexdigest()
            plan = Plan(np.array([0., .05]), np.array([0., .04]), None, None, .3, folder, digest)
            (folder / "registration.json").write_text(json.dumps(dict(scene_placement="external_registration", source="external_camera_frame")))
            (folder / "sim-commands.csv").write_bytes(b"test motor commands")
            (folder / "feasibility.json").write_text(json.dumps(dict(frames=2, frames_passing_motion_screen=2, command_sha256=digest)))
            file = folder / "frame-review.csv"
            file.write_text("within_motion_screen,replay_time_s,recording_time_s\n1,0,0\n1,.05,.04\n")
            plan.require_lab_run()
            file.write_text(file.read_text().replace(".04", ".4"))
            with self.assertRaisesRegex(ValueError, "timestamps differ"):
                plan.require_lab_run()
            plan.command_sha256 = hashlib.sha256(b"other trajectory").hexdigest()
            with self.assertRaisesRegex(ValueError, "exact motor-command file"):
                plan.require_lab_run()

    def test_live_entry_rejects_saved_fixture_before_opening_a_topic(self):
        with self.assertRaisesRegex(ValueError, "measured lab registration"):
            play_on_session(RUN, {}, None, None, None, stopping=lambda: False)

    def test_gripper_fault_stops_arms_before_release(self):
        order = []
        arms, hands = Mock(), Mock()
        arms.stop.side_effect = lambda *_: order.append("arm HOLD")
        def release(*_):
            order.append("release")
            return True
        hands.freeze.side_effect = release
        hands.fault.return_value = {"reason": "one_hand_fault"}
        bridge = ReplayBridge(Plan.load(RUN), None, arms, hands, None)
        bridge.active, bridge.started = True, time.monotonic()
        with self.assertRaisesRegex(RuntimeError, "Gripper fault"):
            bridge.step({"timestamp_s": time.monotonic()})
        self.assertEqual(order, ["arm HOLD", "release"])
        self.assertFalse(bridge.active)
        arms.receive.assert_not_called()
        hands.set_target.assert_not_called()

    def test_persistently_stale_gripper_feedback_sends_no_target(self):
        hands, arms = Mock(), Mock()
        hands.fault.return_value = None
        hands.observation.return_value = {"fresh": False, "why": ["left stale"]}
        bridge = ReplayBridge(Plan.load(RUN), None, arms, hands, None)
        bridge.active, bridge.started = True, time.monotonic()
        with self.assertRaisesRegex(RuntimeError, "Gripper feedback is stale"):
            bridge.step({"timestamp_s": time.monotonic()})
        arms.receive.assert_not_called()
        hands.set_target.assert_not_called()
        arms.stop.assert_called_once()
        hands.freeze.assert_called_once()

    def test_lost_enable_ack_stops_both(self):
        hands, arms = Mock(), Mock()
        hands.ready.return_value = hands.fault.return_value = None
        hands.sim_boards = [object()]
        arms.receive.side_effect = TimeoutError("lost acknowledgement")
        bridge = ReplayBridge(Plan.load(RUN), None, arms, hands, None)
        feedback = dict(timestamp_s=time.monotonic(), joint_positions=dict.fromkeys((LIFT,*JOINTS), 0.),
                        joint_velocities=dict.fromkeys((LIFT,*JOINTS), 0.), gripper_state=dict(left="absent", right="absent"))
        with self.assertRaisesRegex(TimeoutError, "lost acknowledgement"):
            bridge.begin(feedback)
        arms.stop.assert_called_once()
        hands.freeze.assert_called_once()
        hands.set_target.assert_not_called()

    def test_topic_acceptance_and_hold(self):
        request, status = Mock(), Mock()
        request.put.return_value = True
        port = ZiRequests(request, status)
        now = time.monotonic()
        status.get.return_value = dict(phase="running", request_id=2, manual_tcp=dict(enabled=True), published_s=now)
        port.receive(dict(id=2, operation="interactive_target"), {}, now)
        status.get.return_value = dict(phase="running", request_id=-2, manual_tcp=dict(enabled=False), published_s=now)
        port.stop({}, "finished")
        self.assertEqual(request.put.call_args.args[0]["operation"], "hold")
