"""Test mount_check.py's picture-motion analysis with a reproducible grayscale image."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
ROOT = Path(__file__).resolve().parents[1]


def _module():
    spec = importlib.util.spec_from_file_location("mount_check", ROOT / "scripts/mount_check.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_spin_and_shifts_are_told_apart():
    mc = _module()
    rng = np.random.default_rng(42)
    img = np.full((720, 960), 128, dtype=np.uint8)
    for x, y, radius, shade in rng.integers([20, 20, 3, 0], [940, 700, 15, 256], (700, 4)):
        cv2.circle(img, (int(x), int(y)), int(radius), int(shade), -1)
    img = cv2.GaussianBlur(img, (5, 5), 0)
    h, w = img.shape
    crop = lambda a: a[100:h - 100, 150:w - 150]            # drop the borders the moves fill with black
    spun = cv2.warpAffine(img, cv2.getRotationMatrix2D((w / 2, h / 2), 8, 1.0), (w, h))   # CCW on screen
    m = mc.image_motion(crop(img), crop(spun))
    assert mc.classify(m) == "spin" and m[0] == pytest.approx(8, abs=1)
    right = cv2.warpAffine(img, np.float32([[1, 0, 60], [0, 1, 0]]), (w, h))
    m = mc.image_motion(crop(img), crop(right))
    assert mc.classify(m) == "sideways" and m[1] == pytest.approx(60, abs=3)
    down = cv2.warpAffine(img, np.float32([[1, 0, 0], [0, 1, 50]]), (w, h))
    m = mc.image_motion(crop(img), crop(down))
    assert mc.classify(m) == "updown" and m[2] == pytest.approx(50, abs=3)
    assert mc.classify(mc.image_motion(crop(img), crop(img))) == "none"
