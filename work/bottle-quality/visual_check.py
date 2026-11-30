"""Follow one point on the gripper and one on the bottle in the opposite camera."""

from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageDraw


def match(a, previous_patch, xy, radius):
    x, y = xy
    h, w = previous_patch.shape
    xmin = max(w // 2, x - radius)
    xmax = min(a.shape[1] - w // 2 - 1, x + radius)
    ymin = max(h // 2, y - radius)
    ymax = min(a.shape[0] - h // 2 - 1, y + radius)
    roi = a[ymin - h // 2 : ymax + h // 2 + 1, xmin - w // 2 : xmax + w // 2 + 1]
    windows = np.lib.stride_tricks.sliding_window_view(roi, (h, w))
    target = previous_patch - previous_patch.mean()
    center = windows - windows.mean(axis=(2, 3), keepdims=True)
    corr = np.sum(center * target, axis=(2, 3)) / (
        np.sqrt(np.sum(center**2, axis=(2, 3)) * np.sum(target**2)) + 1e-9
    )
    iy, ix = np.unravel_index(np.argmax(corr), corr.shape)
    return (int(xmin + ix), int(ymin + iy)), float(corr[iy, ix])


def check(root, t0):
    meta = json.loads((root / "meta.json").read_text())
    frames = [
        ((t - t0) * 1e-9, root / name)
        for t, name in meta["cams"]["right"]
        if 23.82 < (t - t0) * 1e-9 < 24.19
    ]
    # Pixel centers manually located on the first visible frame. Both are away from the moving fingertips.
    seeds = [(42, 82), (154, 45)]
    first = np.asarray(Image.open(frames[0][1]).convert("L"), dtype=float)
    patches = [first[y - 7 : y + 8, x - 8 : x + 9] for x, y in seeds]
    prev = seeds
    track = []
    montage = Image.new("RGB", (6 * 212, 146), "white")
    for i, (t, file) in enumerate(frames):
        im = Image.open(file)
        a = np.asarray(im.convert("L"), dtype=float)
        matched = [match(a, p, xy, 17) for xy, p in zip(prev, patches)]
        prev = [xy for xy, sc in matched]
        track.append([t, *prev[0], *prev[1], min(sc for xy, sc in matched)])
        d = ImageDraw.Draw(im)
        for (x, y), col in zip(prev, ["#e74c3c", "#009674"]):
            d.ellipse((x - 7, y - 7, x + 7, y + 7), outline=col, width=2)
        montage.paste(im.crop((0, 22, 212, 145)), (i * 212, 0))
        ImageDraw.Draw(montage).text((i * 212 + 4, 127), f"{t:.3f} s", fill="black")
    montage.save(Path(__file__).parent / "anchors.jpg")
    return np.array(track)
