"""A passive screw guide for the cap, which becomes a free body at the end of the thread."""

import math
import xml.etree.ElementTree as ET

import numpy as np


def add_detachable_cap(root, bottle, config):
    lead = float(config["lead_m_per_turn"])
    turns = float(config["turns_to_release"])
    if not all(math.isfinite(x) and x > 0 for x in (lead, turns)):
        raise ValueError("Thread lead and turns to release must be positive and finite")

    cap = bottle.find("body[@name='entity_aquafina_cap']")
    neck_pos = np.fromstring(cap.get("pos"), sep=" ")
    bottle.remove(cap)
    guide = ET.SubElement(bottle, "body", name="cap_thread_guide", pos=cap.get("pos"))
    ET.SubElement(
        guide, "inertial", pos="0 0 0", mass="0.0001", diaginertia="1e-8 1e-8 1e-8"
    )
    yaw = cap.find("joint")
    cap.remove(yaw)
    # Positive relative yaw opens a right-hand thread viewed from above the neck.
    yaw.set("range", f"0 {2 * math.pi * turns + 0.2}")
    yaw.set("limited", "true")
    yaw.set("armature", "0.000002")
    guide.append(yaw)
    ET.SubElement(
        guide,
        "joint",
        name="cap_thread_travel",
        type="slide",
        axis="0 0 1",
        damping="0.01",
        armature="0.0001",
        limited="false",
    )
    cap.set(
        "pos", " ".join(map(str, np.fromstring(bottle.get("pos"), sep=" ") + neck_pos))
    )
    ET.SubElement(cap, "freejoint", name="cap_free_pose")
    root.find("worldbody").append(cap)
    equality = root.find("equality")
    if equality is None:
        equality = ET.SubElement(root, "equality")
    ET.SubElement(
        equality,
        "joint",
        name="cap_screw_lead",
        joint1="cap_thread_travel",
        joint2=yaw.get("name"),
        polycoef=f"0 {lead / (2 * math.pi)} 0 0 0",
        solref="0.002 1",
        solimp="0.9999 0.99999 0.0001",
    )
    ET.SubElement(
        equality,
        "weld",
        name="cap_thread_engaged",
        body1=guide.get("name"),
        body2=cap.get("name"),
        relpose="0 0 0 1 0 0 0",
        torquescale="1",
        solref="0.002 1",
        solimp="0.9999 0.99999 0.0001",
    )

    # The exterior cylinder contacts fingers/table. Only the hollow interior contacts
    # the bottle mesh, whose neck extends inside the seated cap.
    neck = bottle.find("geom[@name='entity_aquafina_silver_body']")
    neck.set("conaffinity", str(int(neck.get("conaffinity")) | 4))
    interior = dict(
        contype="4", conaffinity="0", group="3", mass="0", friction="0.55 0.003 0.001"
    )
    ET.SubElement(
        cap,
        "geom",
        name="cap_inner_lid",
        type="cylinder",
        pos="0 0 0.0067",
        size="0.0193 0.0006",
        **interior,
    )
    for k in range(12):
        angle = 2 * math.pi * k / 12
        radius = 0.01922
        ET.SubElement(
            cap,
            "geom",
            name=f"cap_inner_wall_{k}",
            type="box",
            pos=f"{radius * math.cos(angle)} {radius * math.sin(angle)} -0.0005",
            size="0.00025 0.00514 0.0069",
            euler=f"0 0 {angle}",
            **interior,
        )


class ThreadRelease:
    def __init__(self, model, config):
        self.latch = model.equality("cap_thread_engaged").id
        self.yaw = model.jnt_qposadr[model.joint("entity_aquafina_cap_yaw").id]
        self.threshold = 2 * math.pi * float(config["turns_to_release"])

    def update(self, data):
        if data.eq_active[self.latch] and data.qpos[self.yaw] >= self.threshold:
            data.eq_active[self.latch] = False
            return True
        return False
