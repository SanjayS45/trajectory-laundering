"""Full-resolution force readings from each tip, on a shared clock and force scale."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out = Path(__file__).resolve().parents[2] / "outputs" / "Bottle motion audit"
with (out / "bottle-native-grippers.csv").open() as f:
    rows = list(csv.DictReader(f))

fig, axes = plt.subplots(2, 1, figsize=(10, 4.1), sharex=True, sharey=True)
fig.subplots_adjust(left=0.10, right=0.98, top=0.78, bottom=0.16, hspace=0.36)
fig.text(
    0.06,
    0.91,
    "Fingertip force across the whole bottle recording",
    weight="bold",
    fontsize=17,
    color="#21354b",
)
for ax, hand in zip(axes, ("left", "right")):
    series = [r for r in rows if r["hand"] == hand]
    t = np.array([float(r["seconds_from_first_pose"]) for r in series])
    for tip, color in zip(("left", "right"), ("#006c76", "#bf542a")):
        force = [float(r[f"tip_{tip}_force_N"] or "nan") for r in series]
        ax.plot(t, force, color=color, lw=0.75, label=f"{tip.title()} fingertip")
    ax.axhline(0, color="#677989", alpha=0.3, lw=0.6)
    ax.set_title(
        hand.title() + " gripper",
        loc="left",
        fontsize=11,
        weight="bold",
        color="#283849",
    )
    ax.set_ylabel("Force (N)", fontsize=9)
    ax.grid(axis="y", alpha=0.12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#bac3cd")
    ax.set(
        xlim=(0, max(float(r["seconds_from_first_pose"]) for r in rows)),
        ylim=(-1.6, 8.5),
        yticks=(0, 3, 6),
    )
    ax.tick_params(labelsize=9)
axes[0].legend(
    loc="upper right", bbox_to_anchor=(1, 1.37), ncol=2, frameon=False, fontsize=9
)
axes[-1].set_xlabel("Time from first recorded pose (seconds)", fontsize=10)
fig.savefig(out / "bottle-full-force.png", dpi=160, facecolor="white")
