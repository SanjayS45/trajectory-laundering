from pathlib import Path

from PIL import ImageFont


def font(size, bold=False):
    mac_face = "Arial Bold.ttf" if bold else "Arial.ttf"
    linux_face = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for face in (Path("/System/Library/Fonts/Supplemental") / mac_face, linux_face):
        try:
            return ImageFont.truetype(str(face), size)
        except OSError:
            continue
    return ImageFont.load_default()
