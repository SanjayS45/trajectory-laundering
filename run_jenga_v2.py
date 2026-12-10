"""Download (tabular only), load and summarize the jakmilller/jenga-v2 dataset.

    .venv/bin/python run_jenga_v2.py [--root data/jenga_v2] [--out results/jenga_v2]

Writes ``summary.json`` (per-episode push geometry in the SO-100 base frame
plus dataset statistics) and ``push_profiles.png``.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from trajlaunder import so100


def _jsonable(x):
    if isinstance(x, np.ndarray):
        return x.round(6).tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, tuple):
        return list(x)
    return x


def episode_row(ep) -> dict:
    m = ep.meta
    keys = ["episode_index", "fps", "path_length_m", "workspace_min",
            "workspace_max", "push_found", "push_start_idx", "push_end_idx",
            "approach_end_idx", "engaged_window", "engaged_window_source",
            "push_dir", "push_dir_horizontal", "push_depth_m", "push_dz_m",
            "push_speed_mps", "push_speed_median_mps", "push_duration_s",
            "push_straightness", "push_monotonicity", "push_lateral_rms_m",
            "push_heading_dev_deg", "knee_idx", "push_depth_after_knee_m",
            "push_speed_before_knee_mps", "push_speed_after_knee_mps",
            "contact_pose", "knee_pose", "push_end_pose", "flags"]
    row = {"episode_id": ep.episode_id, "duration_s": ep.duration,
           "n_frames": len(ep),
           "grip_min_m": float(np.min(ep.grip)),
           "grip_max_m": float(np.max(ep.grip))}
    row.update({k: _jsonable(m.get(k)) for k in keys})
    row["push_action_depth_m"] = _jsonable(m["push_action"]["push_depth_m"])
    return row


def dataset_stats(eps) -> dict:
    ok = [e for e in eps if e.meta["push_found"]]
    D = np.array([e.meta["push_dir"] for e in ok])
    H = np.array([e.meta["push_dir_horizontal"] for e in ok])
    depth = np.array([e.meta["push_depth_m"] for e in ok])
    spd = np.array([e.meta["push_speed_mps"] for e in ok])
    spd_med = np.array([e.meta["push_speed_median_mps"] for e in ok])
    dur = np.array([e.meta["push_duration_s"] for e in ok])
    C = np.array([e.meta["contact_pose"][:3, 3] for e in ok])
    E = np.array([e.meta["push_end_pose"][:3, 3] for e in ok])
    head = np.degrees(np.arctan2(H[:, 1], H[:, 0]))
    mean_d = D.mean(0)
    pct = lambda x: {"p10": float(np.percentile(x, 10)),
                     "median": float(np.median(x)),
                     "p90": float(np.percentile(x, 90))}
    return {
        "n_episodes": len(eps), "n_push_found": len(ok),
        "duration_s": pct([e.duration for e in eps]),
        "path_length_m": pct([e.meta["path_length_m"] for e in eps]),
        "push_depth_m": pct(depth),
        "push_speed_mean_mps": pct(spd),
        "push_speed_median_mps": pct(spd_med),
        "push_duration_s": pct(dur),
        "push_depth_after_knee_m": pct([e.meta["push_depth_after_knee_m"]
                                        for e in ok]),
        "push_speed_before_knee_mps": pct(
            [e.meta["push_speed_before_knee_mps"] for e in ok]),
        "push_speed_after_knee_mps": pct(
            [e.meta["push_speed_after_knee_mps"] for e in ok]),
        "push_dir_mean": (mean_d / np.linalg.norm(mean_d)).round(4).tolist(),
        "push_dir_resultant_length": float(np.linalg.norm(mean_d)),
        "push_heading_deg": pct(head) | {"std": float(np.std(head))},
        "push_dz_m": pct([e.meta["push_dz_m"] for e in ok]),
        "contact_pos_median": np.median(C, 0).round(4).tolist(),
        "contact_pos_std": C.std(0).round(4).tolist(),
        "push_end_pos_median": np.median(E, 0).round(4).tolist(),
        "push_end_pos_std": E.std(0).round(4).tolist(),
        "flagged": {e.episode_id: e.meta["flags"] for e in eps
                    if e.meta["flags"]},
        "frame": "so100_base: origin on table under pan axis, x fwd, y left, "
                 "z up (see trajlaunder/so100.py)",
    }


def plot_profiles(eps, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for ep in eps:
        m = ep.meta
        if not m["push_found"]:
            continue
        s, e = m["push_start_idx"], m["push_end_idx"]
        t = ep.times - ep.times[s]
        P = so100._smooth(ep.positions)
        d = (P - P[s]) @ m["push_dir"]
        lo, hi = max(0, s - 45), min(len(ep), e + 45)
        ax[0].plot(t[lo:hi], 1000 * d[lo:hi], color="0.6", lw=0.7)
        ax[0].plot(t[s:e + 1], 1000 * d[s:e + 1], color="tab:blue", lw=1.0)
        seg = ep.positions[s:e + 1]
        ax[1].plot(seg[:, 0], seg[:, 1], lw=0.8)
        ax[1].plot(*seg[0, :2], "k.", ms=3)
        k = m["knee_idx"]
        ax[0].plot(t[k], 1000 * d[k], "r.", ms=3)
    ax[0].axvline(0, color="k", lw=0.5)
    ax[0].set_xlabel("time from push start (s)")
    ax[0].set_ylabel("TCP displacement along push dir (mm)")
    ax[0].set_title("Push profiles (blue = segmented push, grey = +/-1.5 s,\nred = knee)", fontsize=10)
    ax[0].grid(alpha=0.3)
    ax[1].set_aspect("equal")
    ax[1].set_xlabel("x fwd (m)")
    ax[1].set_ylabel("y left (m)")
    ax[1].set_title("Push segments, top view (dot = start)")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=so100.DEFAULT_ROOT)
    ap.add_argument("--out", default="results/jenga_v2")
    args = ap.parse_args()

    if not so100.have_data(args.root):
        print(f"downloading tabular files of {so100.REPO} -> {args.root}")
        got = so100.download(args.root)
        print(f"  {len(got)} files")
    eps = so100.load_jenga_v2(args.root)
    os.makedirs(args.out, exist_ok=True)

    hdr = (f"{'id':>4} {'sec':>5} {'path_m':>6} {'depth_mm':>8} "
           f"{'push_dir (x,y,z)':>22} {'mm/s':>5} {'dur_s':>5}  flags")
    print(hdr)
    print("-" * len(hdr))
    for ep in eps:
        m = ep.meta
        d = m["push_dir"]
        print(f"{m['episode_index']:>4} {ep.duration:5.1f} "
              f"{m['path_length_m']:6.2f} {1000 * m['push_depth_m']:8.1f} "
              f"  ({d[0]:+.2f},{d[1]:+.2f},{d[2]:+.2f})"
              f" {1000 * m['push_speed_mps']:5.1f} {m['push_duration_s']:5.1f}"
              f"  {','.join(m['flags'])}")

    stats = dataset_stats(eps)
    print("\nmedian push depth %.1f mm, median mean-speed %.1f mm/s, "
          "mean dir %s (resultant %.2f), heading std %.1f deg, %d/%d pushes"
          % (1000 * stats["push_depth_m"]["median"],
             1000 * stats["push_speed_mean_mps"]["median"],
             stats["push_dir_mean"], stats["push_dir_resultant_length"],
             stats["push_heading_deg"]["std"], stats["n_push_found"],
             stats["n_episodes"]))

    out = {"source": f"hf:{so100.REPO}", "stats": stats,
           "episodes": [episode_row(e) for e in eps]}
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    plot_profiles(eps, os.path.join(args.out, "push_profiles.png"))
    print(f"wrote {args.out}/summary.json and push_profiles.png")


if __name__ == "__main__":
    main()
