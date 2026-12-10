"""Plot the measured and estimated positions and the independent camera check."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

out = Path(__file__).resolve().parents[2] / "outputs" / "Bottle motion audit"
report = json.loads((out / "audit.json").read_text())
with (out / "bottle-poses.csv").open() as handle:
    left = [row for row in csv.DictReader(handle) if row["hand"] == "left"]
time = np.array([float(row["seconds_from_first_pose"]) for row in left])


def positions(source):
    return np.array(
        [[float(row[f"{source}_{axis}_m"] or "nan") for axis in "xyz"] for row in left]
    )


raw = positions("raw")
candidate = positions("candidate")
repair = report["bounded_repair"]
start, end = np.round([repair["start_s"], repair["end_s"]], 9)
a, b = [np.argmin(abs(time - t)) for t in (start, end)]
chord = raw[b] - raw[a]
navy, rust, teal = "#254663", "#ae481b", "#007767"
fig, (opening, bounded) = plt.subplots(1, 2, figsize=(11.3, 4.55))
fig.subplots_adjust(left=0.085, right=0.979, top=0.72, bottom=0.23, wspace=0.3)
fig.text(
    0.038,
    0.94,
    "Two jumps in the recorded left-hand position",
    fontsize=19,
    weight="bold",
    color="#132b3f",
)
fig.text(
    0.038,
    0.866,
    "Bottle demonstration  ·  UMI005  ·  Time measured from the first tracking sample",
    fontsize=11,
    color="#455362",
)
for ax in (opening, bounded):
    ax.spines[["right", "top"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bdc7c9")
    ax.tick_params(colors="#425363", labelsize=9)
    ax.grid(axis="y", alpha=0.16)
    ax.set_xlabel("Time (seconds)", fontsize=10)
opening.set_title(
    "Opening reach · left unresolved", loc="left", fontsize=12, weight="bold"
)
visible = time <= 3.22
opening.axvspan(0, 2.90, color="#eff2f4")
opening.plot(
    time[visible],
    100 * np.linalg.norm(raw[visible] - raw[0], axis=1),
    color=navy,
    linewidth=2,
)
opening.text(0.15, 7, "Same reported XYZ\nfor 2.90 seconds", fontsize=10, color=navy)
opening.annotate(
    "13.0 cm step",
    xy=(2.91, 12),
    xytext=(1.35, 12.7),
    fontsize=9,
    color=navy,
    arrowprops={"arrowstyle": "->", "color": navy},
)
opening.set(
    xlim=(-0.05, 3.22),
    ylim=(-0.7, 17),
    ylabel="Distance from first reported position (cm)",
)
bounded.set_title(
    "Later reach · estimated between anchors", loc="left", fontsize=12, weight="bold"
)
span = slice(a, b + 1)
for xyz, color, label, style in [
    (raw, navy, "Recorded position", "-"),
    (candidate, rust, "Estimated position", "--"),
]:
    progress = (xyz[span] - raw[a]) @ chord / (chord @ chord)
    bounded.plot(
        time[span], progress, color=color, label=label, linestyle=style, linewidth=2.4
    )
check = repair["camera_check"]
bounded.scatter(
    [c["seconds_from_first_pose"] for c in check],
    [c["image_plane_progress"] for c in check],
    label="Opposite camera (2D)",
    c=teal,
    marker="D",
    s=38,
    zorder=4,
    edgecolors="white",
    linewidths=0.6,
)
bounded.yaxis.set_major_formatter(PercentFormatter(1))
bounded.set(
    xlim=(23.844, 24.166),
    ylim=(-0.06, 1.08),
    ylabel="Fraction of start-to-end displacement",
)
bounded.set_xticks([23.85, 23.90, 23.95, 24, 24.05, 24.10, 24.15])
bounded.legend(loc="upper left", fontsize=8.5, frameon=False)
fig.text(
    0.038,
    0.05,
    "Camera points track the gripper relative to the bottle in the image. They check timing along the reach. Depth remains uncertain.",
    fontsize=10,
    color="#455362",
)
fig.savefig(out / "bottle-tracking.png", dpi=160, facecolor="white")
