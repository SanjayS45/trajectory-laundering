"""Monte Carlo evaluation of head-camera bottle localisation (trajlaunder.perception).

One HexSim build (bottle welded to the table); each sample re-poses the bottle
(with its cap), the marker plate and the table exactly as HexSim would have
built them for that WorldParams, and renders the head camera through the
deploy repo's own renderer. Images are corrupted like a ZED frame (sensor
noise, slight blur, brightness/contrast).

Reports, per marker placement candidate, bottle position error (mm) and yaw
error (deg): mean / p95 / max, and detection failure rate; the sensitivity to
camera-extrinsic errors (synthetic +/-1 deg, +/-5 mm, and the real
CAD-vs-calibration-json discrepancy); and the cap-height-from-depth error at
the marker-estimated pose.

    OMP_NUM_THREADS=1 PYTHONPATH=. external/hexfellow-deploy-106/.venv/bin/python run_perception_eval.py [N]
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from trajlaunder import bottle as bt  # noqa: E402
from trajlaunder import perception as P  # noqa: E402
from trajlaunder.hexsim import PREFIX, HexSim, WorldParams  # noqa: E402

OUT = Path(__file__).resolve().parent / "results" / "perception"
CANDIDATES = {
    "back_left (+0.06,+0.09)": (0.06, 0.09),
    "back_left_far (+0.10,+0.08)": (0.10, 0.08),
    "left (0.00,+0.11)": (0.0, 0.11),
    "back (+0.11,0.00)": (0.11, 0.0),
}
RECOMMENDED = "back_left (+0.06,+0.09)"
X_RANGE, Y_RANGE, YAW_DEG = (0.36, 0.46), (-0.12, -0.02), (-10, 10)


# ----------------------------------------------------------------------
# Scene re-posing (equivalent to rebuilding HexSim with a new WorldParams)
# ----------------------------------------------------------------------

class Reposer:
    def __init__(self, sim: HexSim):
        assert sim.world.bottle_fixed, "re-posing moves the bottle body; use a fixed bottle"
        self.sim = sim
        m = sim.model
        w = sim.world
        self.bottle_bid = m.body(PREFIX + "body").id
        self.marker_bid = m.body(PREFIX + "marker").id
        self.table_bid = m.body("entity_table_body").id
        self.table_dx = float(m.body_pos[self.table_bid][0] - w.bottle_xy[0])

    def place(self, x, y, yaw, offset):
        sim = self.sim
        m, d, mj = sim.model, sim.data, sim.plant.mj
        z = sim.world.table_top_z
        T1 = P.make_T(P.rot_z(yaw), [x, y, z])
        quat = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        m.body_pos[self.bottle_bid] = [x, y, z]
        m.body_quat[self.bottle_bid] = quat
        mp = T1 @ np.array([offset[0], offset[1], 0.0, 1.0])
        m.body_pos[self.marker_bid] = [mp[0], mp[1], z + 0.0005]
        m.body_quat[self.marker_bid] = quat
        m.body_pos[self.table_bid][0] = x + self.table_dx
        mj.mj_forward(m, d)
        # Ground truth in the robot base frame (the base creeps slightly on
        # its planar joints in sim; arms are controlled in the base frame).
        return sim.bottle_pose()


# ----------------------------------------------------------------------
# ZED-like corruption
# ----------------------------------------------------------------------

def corrupt(img, rng):
    f = img.astype(np.float32)
    s = rng.uniform(0.3, 0.8)
    f = cv2.GaussianBlur(f, (0, 0), s)
    c, b = rng.uniform(0.85, 1.15), rng.uniform(-20, 20)
    f = (f - 128) * c + 128 + b
    sigma = rng.uniform(3, 6)
    f = f + rng.normal(0, sigma, f.shape)
    return np.clip(f, 0, 255).astype(np.uint8), dict(blur=s, contrast=c, brightness=b, noise=sigma)


def errors(T_est, T_gt):
    dp = np.linalg.norm(T_est[:2, 3] - T_gt[:2, 3]) * 1000
    dyaw = np.degrees(float(P.wrap(P.yaw_of(T_est[:3, :3]) - P.yaw_of(T_gt[:3, :3]))))
    return float(dp), float(dyaw)


def stats(pos, yaw, n_total):
    pos, yaw = np.asarray(pos), np.abs(np.asarray(yaw))
    if len(pos) == 0:
        return dict(n=n_total, failures=n_total, failure_rate=1.0)
    return dict(n=n_total, failures=n_total - len(pos),
                failure_rate=(n_total - len(pos)) / n_total,
                pos_mm=dict(mean=float(pos.mean()), p95=float(np.percentile(pos, 95)),
                            max=float(pos.max())),
                yaw_deg=dict(mean=float(yaw.mean()), p95=float(np.percentile(yaw, 95)),
                             max=float(yaw.max())))


def perturb(T_base_cam, rot_deg=(0, 0, 0), trans_m=(0, 0, 0)):
    """Right-multiply an error in the camera's own optical frame.

    rot about optical x = pitch (tilt up/down), y = pan, z = roll.
    """
    import cv2 as _cv
    R = _cv.Rodrigues(np.radians(np.asarray(rot_deg, float)).reshape(3, 1))[0]
    return T_base_cam @ P.make_T(R, trans_m)


def main(n=60, seed=0):
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    world = WorldParams()
    t0 = time.time()
    with HexSim(world=world) as sim:
        print(f"build {time.time() - t0:.1f}s", flush=True)
        sim.idle(0.5)
        K = np.asarray(sim.plant.scene.camera_k, float)
        wh = sim.plant.scene.camera_size_wh
        jp = sim.plant.read()["joint_positions"]
        T_cad = P.camera_pose_in_base(jp)                       # what the sim renders with
        T_cal = P.camera_pose_in_base(jp, source="calibration")  # what hardware uses
        T_mj = P.mujoco_camera_pose(sim.model, sim.data)
        cam_check = dict(
            fk_vs_mujoco_mm=float(np.linalg.norm(T_cad[:3, 3] - T_mj[:3, 3]) * 1000),
            fk_vs_mujoco_deg=P.rot_angle_deg(T_cad[:3, :3].T @ T_mj[:3, :3]),
            cad_vs_calibration_mm=float(np.linalg.norm(T_cad[:3, 3] - T_cal[:3, 3]) * 1000),
            cad_vs_calibration_deg=P.rot_angle_deg(T_cad[:3, :3].T @ T_cal[:3, :3]))
        print(cam_check, flush=True)
        rep = Reposer(sim)

        cal_cases = {
            "nominal": T_cad,
            "pitch +1deg": perturb(T_cad, (1, 0, 0)), "pitch -1deg": perturb(T_cad, (-1, 0, 0)),
            "pan +1deg": perturb(T_cad, (0, 1, 0)), "roll +1deg": perturb(T_cad, (0, 0, 1)),
            "x_base +5mm": P.make_T(p=[0.005, 0, 0]) @ T_cad,
            "y_base +5mm": P.make_T(p=[0, 0.005, 0]) @ T_cad,
            "z_base +5mm": P.make_T(p=[0, 0, 0.005]) @ T_cad,
            "calibration_json (hardware extrinsic)": T_cal,
        }
        res = {k: dict(pos=[], yaw=[], n=0) for k in CANDIDATES}
        res_pnp = dict(pos=[], yaw=[])
        res_noz = dict(pos=[], yaw=[])
        cal = {k: dict(pos=[], yaw=[], dx=[], dy=[]) for k in cal_cases}
        conf, failures, reproj, side = [], [], [], []
        cap_err, cap_miss = [], 0
        fig_done = False
        t1 = time.time()
        for i in range(n):
            x, y = rng.uniform(*X_RANGE), rng.uniform(*Y_RANGE)
            yaw = np.radians(rng.uniform(*YAW_DEG))
            for name, off in CANDIDATES.items():
                T_gt = rep.place(x, y, yaw, off)
                img, cor = corrupt(sim.render_head(), rng)
                T, info = P.estimate_bottle_pose(img, K, T_cad, marker_offset=off,
                                                marker_size=world.marker_size,
                                                marker_id=world.marker_id,
                                                table_z=world.table_top_z)
                res[name]["n"] += 1
                if T is None:
                    failures.append(dict(candidate=name, x=x, y=y, yaw_deg=np.degrees(yaw), **cor))
                    continue
                e = errors(T, T_gt)
                res[name]["pos"].append(e[0])
                res[name]["yaw"].append(e[1])
                if name != RECOMMENDED:
                    continue
                conf.append(info["confidence"])
                reproj.append(info["reproj_err_px"])
                side.append(info["marker_side_px"])
                Tp, _ = P.estimate_bottle_pose(img, K, T_cad, marker_offset=off,
                                              marker_size=world.marker_size, table_z=world.table_top_z,
                                              method="pnp")
                ep = errors(Tp, T_gt)
                res_pnp["pos"].append(ep[0]); res_pnp["yaw"].append(ep[1])
                Tz, _ = P.estimate_bottle_pose(img, K, T_cad, marker_offset=off,
                                              marker_size=world.marker_size, table_z=None)
                ez = errors(Tz, T_gt)
                res_noz["pos"].append(ez[0]); res_noz["yaw"].append(ez[1])
                # Cap height from (noise-free) depth at the ESTIMATED pose.
                depth, robot = sim.render_head_depth_masked()
                h, _ = P.estimate_cap_height(depth, K, T_cad, T, robot_mask=robot)
                h_gt = sim.cap_pose()[2, 3] + bt.CAP_H / 2 - world.table_top_z
                if h is None:
                    cap_miss += 1
                else:
                    cap_err.append((h - h_gt) * 1000)
                for k, Tc in cal_cases.items():
                    Tk, _ = P.estimate_bottle_pose(img, K, Tc, marker_offset=off,
                                                  marker_size=world.marker_size,
                                                  table_z=world.table_top_z)
                    ek = errors(Tk, T_gt)
                    cal[k]["pos"].append(ek[0]); cal[k]["yaw"].append(ek[1])
                    cal[k]["dx"].append(float(Tk[0, 3] - T_gt[0, 3]) * 1000)
                    cal[k]["dy"].append(float(Tk[1, 3] - T_gt[1, 3]) * 1000)
                if not fig_done:
                    over = P.draw_detection(img, info, T, T_cad, K)
                    big = cv2.resize(over, (wh[0] * 2, wh[1] * 2), interpolation=cv2.INTER_NEAREST)
                    c = np.asarray(info["corners_px"]).mean(0)
                    x0 = int(np.clip(c[0] - 30, 0, wh[0] - 60)); y0 = int(np.clip(c[1] - 30, 0, wh[1] - 60))
                    zoom = cv2.resize(over[y0:y0 + 60, x0:x0 + 60], (360, 360),
                                      interpolation=cv2.INTER_NEAREST)
                    big[:360, -360:] = zoom
                    cv2.rectangle(big, (wh[0] * 2 - 360, 0), (wh[0] * 2 - 1, 359), (255, 255, 255), 2)
                    txt = (f"pos err {e[0]:.1f} mm  yaw err {e[1]:+.2f} deg  "
                           f"reproj {info['reproj_err_px']:.2f} px  side {info['marker_side_px']:.0f} px")
                    cv2.putText(big, txt, (10, wh[1] * 2 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                (255, 255, 255), 2, cv2.LINE_AA)
                    cv2.imwrite(str(OUT / "detection.png"), cv2.cvtColor(big, cv2.COLOR_RGB2BGR))
                    fig_done = True
            if (i + 1) % 10 == 0:
                print(f"{i + 1}/{n} samples, {time.time() - t1:.0f}s", flush=True)

    out = dict(
        n_samples=n, seed=seed,
        world=dict(table_top_z=world.table_top_z, lift_m=world.lift_m,
                   nominal_bottle_xy=list(world.bottle_xy), marker_size=world.marker_size),
        sampling=dict(x=list(X_RANGE), y=list(Y_RANGE), yaw_deg=list(YAW_DEG),
                      noise_sigma=[3, 6], blur_sigma_px=[0.3, 0.8], contrast=[0.85, 1.15],
                      brightness=[-20, 20]),
        camera_pose_check=cam_check,
        recommended_marker_offset=list(CANDIDATES[RECOMMENDED]),
        placements={k: stats(v["pos"], v["yaw"], v["n"]) for k, v in res.items()},
        recommended_method_comparison={
            "plane (table_z known, default)": stats(res[RECOMMENDED]["pos"], res[RECOMMENDED]["yaw"],
                                                    res[RECOMMENDED]["n"]),
            "pnp (6-DoF IPPE, flattened)": stats(res_pnp["pos"], res_pnp["yaw"], len(res_pnp["pos"])),
            "plane, table_z from PnP": stats(res_noz["pos"], res_noz["yaw"], len(res_noz["pos"]))},
        calibration_sensitivity={k: dict(**stats(v["pos"], v["yaw"], len(v["pos"])),
                                         mean_bias_mm=[float(np.mean(v["dx"])), float(np.mean(v["dy"]))],
                                         mean_yaw_bias_deg=float(np.mean(v["yaw"])))
                                 for k, v in cal.items()},
        recommended_quality=dict(confidence_mean=float(np.mean(conf)) if conf else None,
                                 reproj_px_mean=float(np.mean(reproj)) if reproj else None,
                                 marker_side_px_mean=float(np.mean(side)) if side else None),
        cap_height_from_depth=dict(
            n=len(cap_err) + cap_miss, misses=cap_miss,
            err_mm=dict(mean=float(np.mean(cap_err)), abs_p95=float(np.percentile(np.abs(cap_err), 95)),
                        abs_max=float(np.max(np.abs(cap_err)))) if cap_err else None),
        failures=failures,
    )
    (OUT / "eval.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("placements", "recommended_method_comparison",
                                          "calibration_sensitivity", "recommended_quality",
                                          "cap_height_from_depth")},
                     indent=1))
    return out


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 60)
