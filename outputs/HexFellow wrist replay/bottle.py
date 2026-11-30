"""Build the free-standing reference bottle and its separate blue cap in MuJoCo."""

import hashlib
import xml.etree.ElementTree as ET
import numpy as np


def lathe(asset, name, profile, n=48):
    points = [
        (r * np.cos(t), r * np.sin(t), z)
        for r, z in profile
        for t in np.arange(n) * 2 * np.pi / n
    ]
    faces = []
    for j in range(len(profile) - 1):
        for k in range(n):
            a = j * n + k
            b = j * n + (k + 1) % n
            faces.extend([(a, b, b + n), (a, b + n, a + n)])
    for k in range(1, n - 1):
        faces.extend(
            [
                (0, k + 1, k),
                (
                    (len(profile) - 1) * n,
                    (len(profile) - 1) * n + k,
                    (len(profile) - 1) * n + k + 1,
                ),
            ]
        )
    ET.SubElement(
        asset,
        "mesh",
        name=name,
        vertex=" ".join(f"{v:.8f}" for p in points for v in p),
        face=" ".join(str(v) for triangle in faces for v in triangle),
    )


def build_bottle(config, scratch, initial_xy):
    b = config["bottle"]
    height, radius = b["bottle_height_m"], b["diameter_m"] / 2
    neck = b["neck_diameter_m"] / 2
    cap_r, cap_h = b["cap_diameter_m"] / 2, b["cap_height_m"]
    root = ET.Element("mujoco")
    assets = ET.SubElement(root, "asset")
    profile = [
        (0.78 * radius, 0),
        (radius, 0.009),
        (radius, 0.122),
        (0.97 * radius, 0.133),
        (0.84 * radius, 0.145),
        (0.65 * radius, 0.154),
        (neck, 0.16),
        (neck, height),
    ]
    lathe(assets, "silhouette", profile)
    world = ET.SubElement(root, "worldbody")
    body = ET.SubElement(world, "body", name="bottle")
    ET.SubElement(body, "freejoint", name="bottle_pose")
    ET.SubElement(
        body, "inertial", pos="0 0 .079", mass=".35", diaginertia=".0011 .0011 .00019"
    )
    ET.SubElement(
        body,
        "geom",
        name="silver_body",
        type="mesh",
        mesh="silhouette",
        rgba=".81 .85 .88 1",
        contype="1",
        conaffinity="2",
        friction=".55 .003 .001",
    )
    ET.SubElement(
        body,
        "geom",
        name="blue_label",
        type="cylinder",
        pos="0 0 .035",
        size=f"{radius + 0.00025} .025",
        rgba=".026 .17 .43 1",
        contype="0",
        conaffinity="0",
    )
    cap = ET.SubElement(body, "body", name="cap", pos=f"0 0 {b['cap_center_height_m']}")
    ET.SubElement(
        cap,
        "joint",
        name="cap_yaw",
        type="hinge",
        axis="0 0 1",
        damping=".002",
        frictionloss=".0005",
    )
    ET.SubElement(
        cap,
        "geom",
        name="cap_shell",
        type="cylinder",
        size=f"{cap_r} {cap_h / 2}",
        mass=".003",
        rgba=".018 .13 .61 1",
        contype="1",
        conaffinity="2",
        friction=".7 .003 .001",
    )
    ET.SubElement(
        cap,
        "geom",
        name="cap_mark",
        type="box",
        pos=f"{cap_r * 0.44} 0 {cap_h / 2 + 0.00023}",
        size=f"{cap_r * 0.43} .0013 .0002",
        rgba=".88 .94 1 1",
        mass="0",
        contype="0",
        conaffinity="0",
    )
    path = scratch / "bottle.xml"
    ET.ElementTree(root).write(path, encoding="utf-8")
    return dict(
        name="aquafina",
        mjcf=str(path.resolve()),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        position_m=[*map(float, initial_xy), config["counter_height_m"]],
        quaternion_xyzw=[0.0, 0.0, 0.0, 1.0],
        initial_joints={},
    )
