"""Stage 5 -- MuJoCo replay of a joint trajectory against a physical tower.

This is the safety interlock between the pipeline and the real arm: a
trajectory has to clear simulation before anyone runs it near a real tower.

What simulation is trusted for, and what it is not:
  * TRUSTED -- kinematic feasibility, joint limits, tracking error under a
    stiff position servo, and whether the arm geometry collides with the tower
    or floor. These transfer to hardware almost exactly, because the same URDF
    drives both and the controller model is the industrial standard.
  * NOT TRUSTED -- the precise contact forces and friction at the block
    interface, and therefore exactly when a real tower would topple. MuJoCo's
    box-stack contact is plausible, not calibrated. Sim validates the
    *trajectory*; the real tower validates the *task*. Every collapse figure
    from here is a relative comparison between pipeline conditions on an
    identical simulated tower, not an absolute prediction of hardware success.

The optional online layer (``abort=True``) is the adaptive behaviour from the
original Jenga proposal: watch the joint tracking error as a proxy for contact
force (the target arm has no joint torque sensing), watch the neighbouring
blocks as a stand-in for the overhead camera, and retract if either says the
push is going wrong.
"""

from __future__ import annotations

import os
import time as _time
from dataclasses import dataclass, field

import mujoco
import numpy as np

from .robot import Robot
from .scene import build_xml
from .tower import Tower

# Success / failure criteria. Stated once so the report can quote them.
EXTRACT_MIN = 0.025       # m the target must travel along its push axis
NEIGHBOUR_MAX = 0.012     # m any other block may move before it's a collapse
TILT_MAX_DEG = 12.0       # deg any other block may tip before it's a collapse


@dataclass
class SimResult:
    success: bool
    collapsed: bool
    aborted: bool
    target_disp: float
    max_neighbour_disp: float
    max_tilt_deg: float
    max_track_err: float          # rad, joint-space servo tracking error
    rms_tcp_err: float            # m, achieved vs commanded TCP position
    unintended_contacts: int      # arm geometry other than the pusher tip
    duration: float
    frames: list = field(default_factory=list)
    detail: dict = field(default_factory=dict)


class JengaSim:
    """Reusable MuJoCo world: one compile, many episodes."""

    def __init__(self, robot: Robot | None = None, tower: Tower | None = None,
                 width: int = 640, height: int = 400):
        self.robot = robot or Robot()
        self.tower = tower or Tower()
        self.model = mujoco.MjModel.from_xml_string(
            build_xml(self.robot, self.tower))
        self.data = mujoco.MjData(self.model)
        m = self.model

        self.jnt_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, l.name)
                        for l in self.robot.links]
        self.qadr = np.array([m.jnt_qposadr[j] for j in self.jnt_ids])
        self.vadr = np.array([m.jnt_dofadr[j] for j in self.jnt_ids])
        self.tcp = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tcp")
        self.pusher = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "pusher")

        self.blocks = self.tower.blocks()
        self.block_bids = np.array([
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b.name)
            for b in self.blocks])
        self.block_gids = np.array([
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, b.name + "_geom")
            for b in self.blocks])
        self.floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")

        arm_bodies = set()
        for l in self.robot.links:
            arm_bodies.add(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY,
                                             l.name + "_link"))
        self.arm_geoms = np.array([g for g in range(m.ngeom)
                                   if m.geom_bodyid[g] in arm_bodies])
        self.default_rgba = m.geom_rgba.copy()
        self._renderer = None
        self.width, self.height = width, height

    # ------------------------------------------------------------------

    def _renderer_get(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, self.height, self.width)
        return self._renderer

    def block_index(self, layer: int, slot: int) -> int:
        for i, b in enumerate(self.blocks):
            if b.layer == layer and b.slot == slot:
                return i
        raise KeyError((layer, slot))

    def reset(self, q0: np.ndarray, settle_s: float = 0.4):
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        d.qpos[self.qadr] = q0
        d.ctrl[:] = q0
        mujoco.mj_forward(m, d)
        for _ in range(int(settle_s / m.opt.timestep)):
            mujoco.mj_step(m, d)

    def _contacts(self, target_gid: int) -> int:
        """Count contacts involving arm geometry that should not be touching.

        The only intended contact in a push is the pusher tip against the
        target block. The arm body brushing a neighbour, or the tool striking
        the floor, are the failure modes the interlock exists to catch.
        """
        d = self.data
        n = d.ncon
        if n == 0:
            return 0
        g1 = d.contact.geom1[:n]
        g2 = d.contact.geom2[:n]
        bad = 0
        for a, b in zip(g1, g2):
            a_arm = a in self._arm_set
            b_arm = b in self._arm_set
            if not (a_arm or b_arm):
                continue
            arm_g, other = (a, b) if a_arm else (b, a)
            if arm_g == self.pusher and other == target_gid:
                continue
            bad += 1
        return bad

    def run(self, q_traj: np.ndarray, times: np.ndarray, target: tuple,
            abort: bool = False, abort_track: float = 0.06,
            abort_neighbour: float = 0.006, record: bool = False,
            fps: int = 30, camera: str = "three_quarter",
            tail_s: float = 0.6, viewer=None,
            speed: float = 1.0) -> SimResult:
        """Execute a joint trajectory and score the outcome."""
        m, d = self.model, self.data
        self._arm_set = set(int(g) for g in self.arm_geoms)
        q_traj = np.asarray(q_traj, dtype=float)
        times = np.asarray(times, dtype=float) - float(times[0])

        # Velocity feedforward. A PD position servo tracking a ramp lags by
        # (kv/kp) * velocity at steady state; commanding q_ref + (kv/kp)*qd_ref
        # cancels that lag exactly, which is what an industrial arm's own
        # controller does. Without it the sim tracked a few millimetres behind,
        # far worse than a real UR5 (+/-0.1 mm repeatability), and every
        # tracking-induced scrape would have been the simulator's fault.
        kp = m.actuator_gainprm[:, 0].copy()
        kv = -m.actuator_biasprm[:, 2].copy()
        lead = np.where(kp > 0, kv / kp, 0.0)
        if len(times) > 2:
            qd_traj = np.gradient(q_traj, times, axis=0)
        else:
            qd_traj = np.zeros_like(q_traj)

        tidx = self.block_index(*target)
        target_gid = int(self.block_gids[tidx])
        push_axis = self.blocks[tidx].push

        # Highlight the target block for the video.
        m.geom_rgba[:] = self.default_rgba
        m.geom_rgba[target_gid] = [0.85, 0.15, 0.12, 1.0]

        self.reset(q_traj[0])
        x0 = d.xpos[self.block_bids].copy()
        R0 = d.xmat[self.block_bids].reshape(-1, 3, 3).copy()

        dt = m.opt.timestep
        t_end = float(times[-1]) + tail_s
        n_steps = int(t_end / dt)
        frame_every = max(int(round(1.0 / (fps * dt))), 1)

        frames = []
        qd_lim = self.robot.qd_max.copy()
        cmd = q_traj[0].copy()
        max_lag = 0.0
        max_track = 0.0
        tcp_sq, tcp_n = 0.0, 0
        unintended = 0
        aborted = False
        abort_t = None
        abort_q = None
        retract_from = None
        others = np.array([i for i in range(len(self.blocks)) if i != tidx])

        wall0 = _time.perf_counter()
        for k in range(n_steps):
            t = k * dt
            if aborted:
                # Retract: reverse along the trajectory from where we stopped
                # back to the start, at the same pace we came in.
                back = max(retract_from - (t - abort_t), 0.0)
                ref = np.array([np.interp(back, times, q_traj[:, j])
                                for j in range(q_traj.shape[1])])
                vel = -np.array([np.interp(back, times, qd_traj[:, j])
                                 for j in range(q_traj.shape[1])])
                if back <= 0.0:
                    vel[:] = 0.0
            else:
                tt = min(t, times[-1])
                ref = np.array([np.interp(tt, times, q_traj[:, j])
                                for j in range(q_traj.shape[1])])
                vel = (np.array([np.interp(tt, times, qd_traj[:, j])
                                 for j in range(q_traj.shape[1])])
                       if t < times[-1] else np.zeros(q_traj.shape[1]))
            # Velocity saturation. A real controller does not obey a command
            # it cannot physically follow: it rate-limits each joint to its
            # speed limit and the arm falls behind. Joints saturate
            # independently, so the *Cartesian* path deviates as well -- which
            # is precisely what makes over-speed replay dangerous near a tower.
            # Without this, the simulated arm would track impossible commands
            # perfectly and flatter the raw-replay condition.
            step = qd_lim * dt
            cmd = cmd + np.clip(ref - cmd, -step, step)
            vel = np.clip(vel, -qd_lim, qd_lim)
            max_lag = max(max_lag, float(np.max(np.abs(ref - cmd))))
            d.ctrl[:] = cmd + lead * vel
            mujoco.mj_step(m, d)

            if k % 5 == 0:
                q_now = d.qpos[self.qadr]
                err = float(np.max(np.abs(q_now - cmd)))
                max_track = max(max_track, err)
                T_ref = self.robot.fk(ref)     # intended pose, pre-saturation
                tcp_sq += float(np.sum((d.site_xpos[self.tcp] - T_ref[:3, 3]) ** 2))
                tcp_n += 1
                unintended += self._contacts(target_gid)

                if abort and not aborted and t < times[-1]:
                    neigh = float(np.max(np.linalg.norm(
                        d.xpos[self.block_bids[others]] - x0[others], axis=1)))
                    if err > abort_track or neigh > abort_neighbour:
                        aborted = True
                        abort_t = t
                        retract_from = min(t, times[-1])
                        abort_q = q_now.copy()

            if viewer is not None and k % 8 == 0:
                # Live window: pace physics to wall-clock time (``speed`` x)
                # and redraw. Purely observational -- the simulation itself is
                # identical with or without a viewer attached.
                if not viewer.is_running():
                    break
                viewer.sync()
                lag = (k * dt) / speed - (_time.perf_counter() - wall0)
                if lag > 0:
                    _time.sleep(lag)

            if record and k % frame_every == 0:
                r = self._renderer_get()
                r.update_scene(d, camera=camera)
                frames.append(r.render().copy())

        # Score the final tower state.
        x1 = d.xpos[self.block_bids]
        R1 = d.xmat[self.block_bids].reshape(-1, 3, 3)
        disp = x1 - x0
        target_disp = float(np.dot(disp[tidx], push_axis))
        neigh_disp = np.linalg.norm(disp[others], axis=1)
        tilts = np.degrees([np.arccos(np.clip(
            (np.trace(R0[i].T @ R1[i]) - 1) / 2, -1, 1)) for i in others])
        max_neigh = float(neigh_disp.max())
        max_tilt = float(np.max(tilts))
        collapsed = max_neigh > NEIGHBOUR_MAX or max_tilt > TILT_MAX_DEG
        success = (target_disp >= EXTRACT_MIN) and not collapsed

        return SimResult(
            success=bool(success), collapsed=bool(collapsed),
            aborted=bool(aborted), target_disp=target_disp,
            max_neighbour_disp=max_neigh, max_tilt_deg=max_tilt,
            max_track_err=float(max_track),
            rms_tcp_err=float(np.sqrt(tcp_sq / max(tcp_n, 1))),
            unintended_contacts=int(unintended), duration=t_end,
            frames=frames,
            detail={"abort_t": abort_t, "max_rate_lag": max_lag,
                    "abort_q": None if abort_q is None else abort_q.tolist()})


def save_video(frames, path: str, fps: int = 30) -> str:
    import imageio.v2 as imageio
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with imageio.get_writer(path, fps=fps, codec="libx264", quality=6,
                            macro_block_size=8) as w:
        for f in frames:
            w.append_data(f)
    return path
