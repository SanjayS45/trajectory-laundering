"""The simulator and the solver must agree, and the tower must stand on its own.

These are the two properties every downstream sim result rests on. If MuJoCo's
kinematics drifted from ours, a "feasible" trajectory could be executed at a
different pose than the one we checked. If the tower crept apart at rest, every
collapse we measured would be partly the simulator's fault.
"""

import mujoco
import numpy as np

from trajlaunder.robot import Robot
from trajlaunder.scene import build_xml
from trajlaunder.tower import Tower


def _model():
    return mujoco.MjModel.from_xml_string(build_xml())


def test_scene_compiles():
    m = _model()
    assert m.nu == 6
    assert m.nbody > 36


def test_mujoco_fk_matches_solver_fk():
    """Sub-millimetre agreement on the TCP pose across random configurations."""
    m = _model()
    d = mujoco.MjData(m)
    r = Robot()
    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tcp")
    jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, l.name)
            for l in r.links]
    qadr = [m.jnt_qposadr[j] for j in jids]
    rng = np.random.default_rng(0)
    for _ in range(50):
        q = rng.uniform(r.q_min, r.q_max)
        d.qpos[qadr] = q
        mujoco.mj_kinematics(m, d)
        T = r.fk(q)
        assert np.allclose(d.site_xpos[site], T[:3, 3], atol=1e-6)
        R_mj = d.site_xmat[site].reshape(3, 3)
        assert np.allclose(R_mj, T[:3, :3], atol=1e-6)


def test_tower_stands_at_rest():
    """Three seconds untouched: no block may drift more than a millimetre."""
    m = _model()
    d = mujoco.MjData(m)
    tw = Tower()
    names = [b.name for b in tw.blocks()]
    bids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in names]
    # Hold the arm well away from the tower.
    d.ctrl[:] = [0.0, -1.57, 0.0, -1.57, 0.0, 0.0]
    d.qpos[[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, l.name)]
            for l in Robot().links]] = d.ctrl[:]
    mujoco.mj_forward(m, d)
    for _ in range(100):                       # settle into contact
        mujoco.mj_step(m, d)
    start = d.xpos[bids].copy()
    for _ in range(1500):                      # 3 s
        mujoco.mj_step(m, d)
    drift = np.linalg.norm(d.xpos[bids] - start, axis=1)
    assert drift.max() < 1e-3, f"max block drift {drift.max() * 1000:.2f} mm"
