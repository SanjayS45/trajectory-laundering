"""Display-only MuJoCo window for api-mode sessions, and hand-pose (TCP) tracking.

Both reuse hexfellow-deploy's display helpers: the robot model is built from the
deployment URDF + assembly and posed from *measured* encoder feedback, so what
you see is the real (or simulated) robot, never a prediction.
"""
import json
import time
from pathlib import Path

import numpy as np

SPACE, KEY_R, KEY_Q, ESCAPE = 32, ord("R"), ord("Q"), 256


def wait_for_backend(session, timeout_s=90.):
    """Wait until the backend wrote its metadata and the controller is running."""
    path = session.output / "backend_metadata.json"
    deadline = time.monotonic() + timeout_s
    while not session.stop_event.is_set():
        status = session.topics["status"].get(timeout=.001) or {}
        backend = session.topics["backend_status"].get(timeout=.001) or {}
        if status.get("fault") or backend.get("fault"):
            raise RuntimeError(status.get("fault") or backend.get("fault"))
        if path.exists() and status.get("phase") == "running":
            return json.loads(path.read_text())
        if time.monotonic() > deadline:
            raise RuntimeError("Robot session did not reach 'running' in time")
        time.sleep(.05)
    return None


class PoseTracker:
    """Robot-only kinematic model posed from measured encoders (no physics, no window)."""

    def __init__(self, metadata, workdir):
        from hexfellow_deploy.hardware_interactive import make_hardware_display
        Path(workdir).mkdir(parents=True, exist_ok=True)
        self.model, self.data = make_hardware_display(metadata, workdir)

    def update(self, measured):
        from hexfellow_deploy.hardware_interactive import apply_encoders
        apply_encoders(self.model, self.data, measured)

    def tcp_base_frame(self):
        """Hand poses in the robot base frame, the frame 'target' actions use."""
        from scipy.spatial.transform import Rotation
        from hexfellow_deploy.interactive import tcp_targets, ROOT_BODY
        base = self.data.body(ROOT_BODY)
        rotation = base.xmat.reshape(3, 3)
        poses = {}
        for side, pose in tcp_targets(self.model, self.data).items():
            poses[side] = dict(
                position_m=(rotation.T @ (np.asarray(pose["position_m"]) - base.xpos)).tolist(),
                quaternion_xyzw=Rotation.from_matrix(
                    rotation.T @ Rotation.from_quat(pose["quaternion_xyzw"]).as_matrix()).as_quat().tolist())
        return poses


class DisplayWindow:
    def __init__(self, session):
        self.session = session

    def run(self):
        import mujoco
        import mujoco.viewer
        from hexfellow_deploy.interactive import make_display_model, apply_snapshot, tcp_targets, write_handles
        from hexfellow_deploy.hardware_interactive import make_hardware_display, apply_encoders
        session = self.session
        metadata = wait_for_backend(session)
        if metadata is None:
            return
        simulated = session.options.backend == "simulation"
        if simulated:
            model, data = make_display_model(session.output / "plant.xml")
        else:
            model, data = make_hardware_display(metadata, session.output / "display")
        events = []
        with mujoco.viewer.launch_passive(model, data, key_callback=events.append,
                                          show_left_ui=False, show_right_ui=False) as viewer:
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 2.7, 135, -20
            while viewer.is_running() and not session.stop_event.is_set():
                started = time.monotonic()
                while events:
                    key = events.pop(0)
                    if key in (KEY_Q, ESCAPE):
                        session.request_stop("window: Q pressed")
                    elif key in (SPACE, KEY_R) and session.panel is not None:
                        session.panel.send("hold")
                status = session.topics["status"].get(timeout=.001) or {}
                with viewer.lock():
                    if simulated:
                        snapshot = session.topics["plant_state"].get(timeout=.001)
                        if snapshot:
                            apply_snapshot(model, data, snapshot)
                    else:
                        row = session.topics["feedback"].get(timeout=.001)
                        if row:
                            apply_encoders(model, data, row["measured"])
                    write_handles(model, data, tcp_targets(model, data))
                viewer.sync(state_only=True)
                # set_texts takes the viewer lock itself: never call it while holding viewer.lock().
                mode = (status.get("diagnostic") or {}).get("mode", status.get("phase", "starting"))
                lines = [f"{'SIMULATION' if simulated else 'REAL ROBOT'} | api mode | {mode}",
                         f"fault: {status.get('fault') or session.health.get('fault') or 'none'}",
                         f"last request error: {status.get('request_error') or 'none'}",
                         f"panel: http://127.0.0.1:{session.options.panel_port}/"]
                viewer.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                   "\n".join(lines), ""),
                                  (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                                   "Space / R: HOLD | Q: end session | physical E-stop for emergencies", "")])
                time.sleep(max(0., started + 1 / 30 - time.monotonic()))
        session.request_stop("window closed")
