"""Prepare original video filmstrips and a separate motion plot for each sampled window."""
import argparse
import csv
import io
import zipfile
from pathlib import Path

import av
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

p = argparse.ArgumentParser()
p.add_argument("clips", type=Path)
p.add_argument("cohort", type=Path)
p.add_argument("out", type=Path)
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
with (a.clips / "answer-key.csv").open() as f:
    key = list(csv.DictReader(f))
with zipfile.ZipFile(a.clips / "Blinded wrist clips.zip") as videos:
    sheet = None
    for i, item in enumerate(key):
        name = item["clip"]
        with av.open(io.BytesIO(videos.read(name+".mp4"))) as src:
            frames = [frame.to_image() for frame in src.decode(video=0)]
        # Keep each view legible and preserve chronological order.
        if i % 4 == 0:
            sheet = Image.new("RGB", (1200, 136*min(4, len(key)-i)), "white")
        y = (i%4)*136
        draw = ImageDraw.Draw(sheet)
        for j, idx in enumerate(np.linspace(0,len(frames)-1,4).astype(int)):
            sheet.paste(frames[idx].resize((300,94)),(300*j,y+28))
            draw.text((300*j+3,y+6),f"{name}   +{idx/15:.1f} s",fill="black")
        if i % 4 == 3 or i == len(key)-1:
            sheet.save(a.out / f"footage-{i//4+1:02d}.jpg", quality=90)
        pose_file = a.cohort / item["session"] / "poses.csv"
        if not pose_file.is_file():
            continue
        start, end = float(item["clip_start_s"]), float(item["clip_end_s"])
        with pose_file.open() as f:
            data = [r for r in csv.DictReader(f) if start <= float(r["seconds_from_first_pose"]) <= end]
        fig, axes = plt.subplots(2, 1, sharex=True, figsize=(9.5, 4), layout="constrained")
        for axis, side in zip(axes, ("left","right")):
            rows = [r for r in data if r["hand"]==side]
            if not rows:
                axis.set_title(side+" — no poses")
                continue
            t = np.array([float(r["seconds_from_first_pose"])-start for r in rows])
            raw = np.array([[float(r[f"raw_{k}_m"]) for k in "xyz"] for r in rows])
            est = np.array([[float(r[f"candidate_{k}_m"] or "nan") for k in "xyz"] for r in rows])
            ok = np.flatnonzero(np.isfinite(raw).all(axis=1))
            if not len(ok): continue
            base = raw[ok[0]]
            for k, color in enumerate(("tab:blue","tab:orange","tab:green")):
                axis.plot(t,100*(raw[:,k]-base[k]),c=color,lw=0.9,alpha=.6,label=f"raw {'XYZ'[k]}")
                mid = np.array([r["filter_action"]=="interpolated" for r in rows])
                if mid.any():
                    axis.plot(t[mid],100*(est[mid,k]-base[k]),".",c=color,ms=3)
            flagged = np.array([r["filter_action"]=="withheld_for_review" for r in rows])
            axis.fill_between(t,0,1,where=flagged,transform=axis.get_xaxis_transform(),color="crimson",alpha=.12)
            axis.set_ylabel(f"{side} (cm)")
        axes[-1].set_xlabel("Seconds into clip")
        axes[0].set_title(f"{name}    Raw XYZ relative to first finite pose; dots = estimates, red shading = withheld")
        fig.savefig(a.out / (name+"-traces.png"), dpi=105)
        plt.close(fig)
