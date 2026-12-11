"""Attach Hunter's two actuated grippers at the documented HexFellow link-7 mounts."""

import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from table_tag import dictionary
from cap import add_detachable_cap

HERE = Path(__file__).resolve().parent
ROBOT = HERE.parents[1] / "work/bottle-replay/wrist-run/plant.xml"
SIDES = ("left", "right")
STEMS = ("maver_x4_asm_7_urdf_SLDASM", "maver_x4_asm_7_urdf_SLDASM2")


def vec(v):
    return " ".join(f"{x:.12g}" for x in v)


def add_tag(world, config):
    # Geometry rasterized directly by the simulated head camera, including the quiet zone.
    t = config["sim_tag_xyz_m"]
    body = ET.SubElement(
        world,
        "body",
        name="table_tag",
        pos=vec(t),
        euler=vec([0, 0, config["sim_tag_yaw_rad"]]),
    )
    family = dictionary(config["dictionary"])
    cells = family.markerSize + 2
    if not 0 <= config["id"] < len(family.bytesList) or config["black_square_m"] <= 0:
        raise ValueError("Invalid marker ID or physical size")
    bits = cv2.aruco.generateImageMarker(family, config["id"], cells * 10)[5::10, 5::10]
    d = config["black_square_m"] / cells
    half_white = d * (cells / 2 + 1)
    midpoint = (cells - 1) / 2
    ET.SubElement(
        body,
        "geom",
        type="box",
        size=vec([half_white, half_white, 0.0001]),
        pos="0 0 -0.00012",
        rgba="1 1 1 1",
        contype="0",
        conaffinity="0",
    )
    for i, j in zip(*np.where(bits == 0)):
        ET.SubElement(
            body,
            "geom",
            type="box",
            size=vec([d / 2, d / 2, 0.00002]),
            pos=vec([(j - midpoint) * d, (midpoint - i) * d, 0]),
            rgba="0 0 0 1",
            contype="0",
            conaffinity="0",
        )


def split_bottle_neck(root, bottle):
    """Keep the visual mesh intact. Model the cylindrical neck separately from the shoulder."""
    body = bottle.find("geom[@name='entity_aquafina_silver_body']")
    mesh = root.find(f"asset/mesh[@name='{body.get('mesh')}']")
    vertices = np.fromstring(mesh.get("vertex"), sep=" ").reshape(-1, 3)
    levels = np.unique(vertices[:, 2])
    neck_bottom, neck_top = levels[-2:]
    rings = [vertices[vertices[:, 2] == z, :2] for z in (neck_bottom, neck_top)]
    radii = np.concatenate([np.linalg.norm(ring, axis=1) for ring in rings])
    if np.ptp(radii) > 1e-5:
        raise ValueError("The selected bottle mesh does not have a cylindrical neck")
    shoulder = vertices[vertices[:, 2] <= neck_bottom]
    visual = ET.SubElement(bottle, "geom", dict(body.attrib))
    visual.attrib.update(
        name="entity_aquafina_bottle_visual", contype="0", conaffinity="0", mass="0"
    )
    ET.SubElement(
        root.find("asset"),
        "mesh",
        name="bottle_shoulder_collision",
        vertex=vec(shoulder.ravel()),
    )
    body.attrib.update(mesh="bottle_shoulder_collision", group="3")
    ET.SubElement(
        bottle,
        "geom",
        name="entity_aquafina_neck",
        type="cylinder",
        pos=vec([0, 0, (neck_bottom + neck_top) / 2]),
        size=vec([radii.mean(), (neck_top - neck_bottom) / 2]),
        group="3",
        mass="0",
        contype=body.get("contype", "1"),
        conaffinity=str(int(body.get("conaffinity", "1")) | 4),
        friction=body.get("friction"),
    )


def build(hunter, fixture, out, *, configure_scene=None):
    tree = ET.parse(ROBOT)
    root = tree.getroot()
    for m in root.findall("asset/mesh[@file]"):
        m.set("file", str((ROBOT.parent / m.get("file")).resolve()))
    for tag in ["keyframe", "size"]:
        element = root.find(tag)
        if element is not None:
            root.remove(element)
    root.find("option").set("timestep", str(fixture.get("physics_step_s", 0.001)))
    root.find("visual/global").set("offwidth", "1280")
    root.find("visual/global").set("offheight", "720")
    remove = set()
    for side, stem in zip(SIDES, STEMS):
        wrist = root.find(f".//body[@name='{stem}_link_7']")
        old = wrist.find("body")
        remove.update(x.get("name") for x in old.iter() if x.get("name"))
        wrist.remove(old)
        model_name = "hunter_" + side
        filename = "umi_gripper.xml" if side == "left" else "umi_gripper_right.xml"
        ET.SubElement(
            root.find("asset"),
            "model",
            name=model_name,
            file=str((hunter / filename).resolve()),
        )
        # Hunter gives root axes in link_7: -y7, -z7, +x7.
        rot = Rotation.from_matrix([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
        frame = ET.SubElement(
            wrist,
            "frame",
            pos="-0.052 0 0.071",
            quat=vec(rot.as_quat(scalar_first=True)),
        )
        ET.SubElement(
            frame, "attach", model=model_name, body="root", prefix=side + "_umi_"
        )
    for body in root.iter("body"):
        for j in list(body.findall("joint")):
            name = j.get("name")
            if name.startswith("mobile_base_") or name == "maver_x4_asm_URDF_joint_1":
                if name.endswith("URDF_joint_1"):
                    pos = np.fromstring(body.get("pos"), sep=" ")
                    body.set("pos", vec(pos + np.array([0, 0, fixture["sim_lift_m"]])))
                remove.add(name)
                body.remove(j)
    for tag in ["contact", "sensor", "actuator"]:
        section = root.find(tag)
        for e in list(section):
            if any(v in remove for v in e.attrib.values()):
                section.remove(e)
    # The original motor interface expects a torque-style position feedforward term.
    # Use explicit MuJoCo position servos with the original gains and torque saturation.
    for a in root.find("actuator"):
        gain = -float(a.get("biasprm").split()[1])
        a.set("gainprm", str(gain))
        a.set("ctrllimited", "true")
    world = root.find("worldbody")
    bottle = world.find("body[@name='entity_aquafina_bottle']")
    yaw = Rotation.from_euler("z", fixture["sim_tag_yaw_rad"])
    center = np.asarray(fixture["sim_tag_xyz_m"]) + yaw.apply(
        np.asarray(fixture["bottle_center_in_tag_m"])
        + fixture.get("bottle_placement_adjustment_m", [0.0, 0.0, 0.0])
    )
    bottle.set("pos", vec(center))
    if configure_scene is not None:
        configure_scene(root, bottle)
    if "cap_thread" in fixture:
        if fixture["cap_thread"].get("bottle_geometry") == "separate_neck":
            split_bottle_neck(root, bottle)
        add_detachable_cap(root, bottle, fixture["cap_thread"])
    add_tag(world, fixture)
    tree.write(out, encoding="utf-8")
    return mujoco.MjModel.from_xml_path(str(out))
