"""Exercise the cap with physical loads on a fixed bottle and no replay timestamps."""

import unittest
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from cap import ThreadRelease, add_detachable_cap
from model import ROBOT, split_bottle_neck


class CapTests(unittest.TestCase):
    def setUp(self):
        plant = ET.fromstring("""
        <mujoco>
          <compiler angle="radian"/>
          <option timestep="0.0005" integrator="implicitfast"/>
          <worldbody>
            <geom type="plane" size="1 1 0.1"/>
            <body name="entity_aquafina_bottle" pos="0 0 0">
              <geom name="entity_aquafina_silver_body" type="cylinder" pos="0 0 0.091"
                    size="0.0185 0.091" conaffinity="2"/>
              <body name="entity_aquafina_cap" pos="0 0 0.177">
                <joint name="entity_aquafina_cap_yaw" axis="0 0 1" damping="0.002" frictionloss="0.0005"/>
                <geom name="entity_aquafina_cap_shell" type="cylinder" size="0.0195 0.0075"
                      conaffinity="2" mass="0.003"/>
              </body>
            </body>
          </worldbody>
        </mujoco>""")
        self.config = {"lead_m_per_turn": 0.003, "turns_to_release": 1.0}
        add_detachable_cap(plant, plant.find("worldbody/body"), self.config)
        self.m = mujoco.MjModel.from_xml_string(ET.tostring(plant, encoding="unicode"))
        self.d = mujoco.MjData(self.m)
        self.release = ThreadRelease(self.m, self.config)
        self.cap = self.m.body("entity_aquafina_cap").id
        self.slide = self.m.jnt_qposadr[self.m.joint("cap_thread_travel").id]

    def advance(self, seconds, torque=0, force=(0, 0, 0), stop_on_release=False):
        self.d.xfrc_applied[self.cap] = [*force, 0, 0, torque]
        events = 0
        for _ in range(round(seconds / self.m.opt.timestep)):
            mujoco.mj_step(self.m, self.d)
            events += self.release.update(self.d)
            if stop_on_release and events:
                break
        mujoco.mj_forward(self.m, self.d)
        self.assertFalse(np.any(self.d.warning.number))
        return events

    def test_seated_cap_clears_actual_bottle_neck(self):
        source = ET.parse(ROBOT)
        plant = ET.fromstring(
            '<mujoco><compiler angle="radian"/><asset/><worldbody/></mujoco>'
        )
        mesh = source.find(".//mesh[@name='entity_aquafina_silhouette']")
        bottle = source.find("worldbody/body[@name='entity_aquafina_bottle']")
        plant.find("asset").append(mesh)
        plant.find("worldbody").append(bottle)
        split_bottle_neck(plant, bottle)
        add_detachable_cap(plant, bottle, self.config)
        model = mujoco.MjModel.from_xml_string(ET.tostring(plant, encoding="unicode"))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        self.assertGreater(model.geom("entity_aquafina_neck").size[0], 0.018)
        collisions = [
            contact
            for contact in data.contact
            if contact.dist < 0
            and any(
                model.geom(geom).name.startswith("cap_inner") for geom in contact.geom
            )
        ]
        self.assertFalse(
            collisions, "A seated cap must clear the neck in the absence of a grip"
        )

    def test_seated_and_reverse_torque(self):
        self.assertEqual(self.advance(0.5), 0)
        self.assertEqual(self.advance(0.5, torque=-0.008), 0)
        self.assertTrue(self.d.eq_active[self.release.latch])
        self.assertLess(abs(self.d.xpos[self.cap, 2] - 0.177), 0.0005)

    def test_unscrew_then_lift_and_drop(self):
        self.assertEqual(self.advance(0.6, torque=0.01), 0)
        yaw = self.d.qpos[self.release.yaw]
        self.assertGreater(yaw, 1)
        self.assertAlmostEqual(
            self.d.qpos[self.slide], yaw * 0.003 / (2 * np.pi), delta=0.0002
        )
        self.assertEqual(self.advance(1.4, torque=0.01, stop_on_release=True), 1)
        self.assertFalse(self.d.eq_active[self.release.latch])
        self.advance(0.12, force=(0, 0, 0.055))
        self.assertGreater(self.d.xpos[self.cap, 2], 0.205)
        self.advance(0.08, force=(0.035, 0, 0))
        self.advance(1.0)
        self.assertGreater(self.d.xpos[self.cap, 0], 0.04)
        self.assertLess(self.d.xpos[self.cap, 2], 0.025)


if __name__ == "__main__":
    unittest.main()
