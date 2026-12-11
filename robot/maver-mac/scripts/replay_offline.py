"""Full, fixed-step MuJoCo replay in free air. No camera, network, serial or hardware backend.

The reference cap comes from the lab log. Start the model at the first solved
pose. No approach, table, bottle or contact is simulated. The simulator's GP80
jaws use binary open/closed commands from the recorded holds. Save the continuous
UMI opening and shear separately. Never use this scene to authorize a real run.
"""
from pathlib import Path
import json
import argparse
from check_recording import load_snapshot
from collections import Counter
import time
import numpy as np
import yaml
import qpsolvers  # load before Pinocchio
from scipy.spatial.transform import Rotation
from maver_mac import PROJECT_ROOT, DEPLOY_ROOT, anchor, replay
from hexfellow_deploy.actuation import deployment
from hexfellow_deploy.interfaces.contract import Action
from hexfellow_deploy.robot.joints import LEFT, RIGHT, LIFT, SIDES
from hexfellow_deploy.simulation import SimulationPlant
from hexfellow_deploy.workspace import activate, build_shared_executor

RUNS = PROJECT_ROOT / "runs"
CAP = (.4616, -.0621, .909)


def scene(output, targets, snapshot=None):
    template = DEPLOY_ROOT / "configs/scenes/cube_on_table.yaml"
    spec = yaml.safe_load(template.read_text())
    for section, key in (("robot", "source_checkout"), ("robot", "assembly"), ("camera", "calibration")):
        spec[section][key] = str((template.parent / spec[section][key]).resolve())
    # The template's furniture is over two metres away. No bottle or tabletop is in the workspace.
    for obj in spec["assemblies"]:
        obj["mjcf"] = str((template.parent / obj["mjcf"]).resolve())
    reach = anchor.Reach()
    if snapshot is not None:
        reach.seed_measured(snapshot, snapshot[LIFT])
    q = reach.q0.copy()
    joints = spec["robot"]["initial_joints"]
    joints[LIFT] = anchor.LIFT_M if snapshot is None else snapshot[LIFT]
    for side, names in (("left", LEFT), ("right", RIGHT)):
        pos, quat = targets[side]
        q, err, angle = reach.solve(side, pos[0], Rotation.from_quat(quat[0]).as_matrix(), q, iters=200)
        if err > reach.tol_m or angle > reach.tol_rad:
            raise ValueError(f"First pose out of reach: {side}, {err}, {angle}")
        joints.update(zip(names, map(float, q[reach.idx[side]])))
    path = output / "free_air.yaml"
    path.write_text(yaml.safe_dump(spec))
    return path


def main():
    if (RUNS / "current_session.json").exists():
        raise SystemExit("End the active session before loading the offline model.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", type=Path, default=RUNS / "replay_prepared/trajectory.npz")
    parser.add_argument("--control", type=Path)
    parser.add_argument("--bottle", type=Path)
    args = parser.parse_args()
    if bool(args.control) != bool(args.bottle):
        parser.error("Provide both saved control log and bottle location")
    snapshot, cap, table = None, CAP, CAP[2] - .175
    if args.control:
        snapshot, location = load_snapshot(args.control, args.bottle)
        cap, table = tuple(location["cap_m"]), location["table_z_m"]
    out = RUNS / time.strftime("offline_%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    print("Simulation only:", out, flush=True)
    t = replay.Trajectory.load(args.trajectory)
    from maver_mac.source_filter import BOTTLE_SESSION
    if Path(t.meta["session_dir"]).name != BOTTLE_SESSION or not anchor.has_contacts(t):
        parser.error("Missing the session 2 bottle anchors")
    if not t.meta.get("source_filter", {}).get("full"):
        print("Offline diagnostic only. The source is incomplete or unaudited.", flush=True)
    targets, pads = anchor.anchored_targets(t, anchor.Placement(cap, .09), anchor.RobotMount(pad_z_m=.005))
    issues = replay.check_envelope(targets) + replay.check_speeds(targets, t.rate_hz)
    if issues:
        raise ValueError(issues)
    holds = t.holds()
    if holds is None:
        raise ValueError("Missing force coverage for simulated holds")
    opened = {side: np.ones(len(t.t_rec), dtype=int) for side in SIDES}
    for side in SIDES:
        for a,b,_ in holds[side]:
            opened[side][(t.t_rec >= a) & (t.t_rec <= b)] = 0
    table_check = replay.check_table(pads, table)
    print("Separate lab table check:", table_check, flush=True)
    activate(DEPLOY_ROOT)
    _, _, profile, metadata = deployment(DEPLOY_ROOT, Path("configs/hardware/general_ik.yaml"), execute=False)
    plant = SimulationPlant(scene(out, targets, snapshot), out, effort_limits=metadata["effort_limits_nm"],
                            profile=profile, realtime=False)
    try:
        plant.acquire()
        dt = profile.control_dt_s
        solver = build_shared_executor(metadata, dt)
        solver.ik.control_clock = plant.clock
        solver.ik.initialize_reference(plant.read(), stationary_reference=True)
        indices = np.rint(t.t_replay / dt).astype(int)
        if indices[0] != 0 or np.any(np.diff(indices) < 1):
            raise ValueError("Need distinct controller ticks for each source sample")
        n = len(indices)
        qpos = np.empty((n,plant.model.nq))
        measured = np.empty((n,2,3))
        goal = np.stack([targets[s][0] for s in SIDES],axis=1)
        counters = Counter()
        k = 0
        for tick in range(int(indices[-1])+1):
            if k+1 < n and indices[k+1] <= tick:
                k += 1
            data = plant.read()
            action = {s: dict(position_m=targets[s][0][k].tolist(), quaternion_xyzw=targets[s][1][k].tolist(),
                              gripper_open=int(opened[s][k])) for s in SIDES}
            solver.submit(Action.from_dict(action),data)
            command, diag = solver.tick(data)
            counters[diag["ik_status"]] += 1
            plant.submit(tick+1, command, solver.ik.last_result.mit)
            plant.advance(dt)
            if plant.acknowledgement(tick+1) is None:
                raise RuntimeError(f"No acknowledgement for simulator step {tick+1}")
            if tick == indices[k]:
                qpos[k] = plant.data.qpos
                measured[k] = [plant.data.site(f"{s}_tcp").xpos for s in SIDES]
                if not np.isfinite(qpos[k]).all() or not np.isfinite(measured[k]).all():
                    raise RuntimeError(f"Non-finite state at sample {k}")
                if k % 2000 == 0:
                    print(f"{k+1}/{n} samples, recording {t.t_rec[k]:.3f} s, {dict(counters)}",flush=True)
        errors = np.linalg.norm(measured-goal,axis=2)*1000
        np.savez_compressed(out/"motion.npz", qpos=qpos, measured=measured, target=goal, t_rec=t.t_rec,
                            t_sim=t.t_replay, opening=np.stack([t.opening[s] for s in SIDES],axis=1),
                            shear=np.stack([t.shear[s] for s in SIDES],axis=1))
        summary = dict(backend="MuJoCo fixed-step, free air", recording_s=[float(t.t_rec[0]),float(t.t_rec[-1])],
                       replay_s=float(t.t_replay[-1]), samples=n, last_index=k, steps_confirmed=tick+1,
                       ik=dict(counters), reference_cap_m=cap, trajectory=str(args.trajectory),
                       lift_m=snapshot[LIFT] if snapshot else anchor.LIFT_M, table_clearance_issues=table_check,
                       grippers="GP80 binary from recorded holds. UMI opening and shear saved separately.",
                       errors_mm={s:dict(zip(("median","p95","max"),np.percentile(errors[:,i],[50,95,100]).round(2).tolist()))
                                  for i,s in enumerate(SIDES)})
        (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
        print(json.dumps(summary,indent=2))
    finally:
        plant.close()


if __name__ == "__main__":
    main()
