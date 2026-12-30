"""Real MuJoCo regression for the can entering the 4C2 palm."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

from autoarm.gripper_4c2 import (EEF_SITE_Z, FINGER_CONTACT_NAMES, GRIPPER_ROOT,
                                 grasp_height_offset)
from autoarm.tcb710_model import build_xml, MODEL_ROOT, scene_kwargs_from_episode

try:
    import mujoco as mj
except ImportError:
    mj = None


class CollisionCompatibilityTests(unittest.TestCase):
    def test_historical_xml_is_unchanged_for_every_solver(self):
        fingerprints = {
            'baseline': '213172d6c7708d79e68dc4024e03af7944e449cf4e6152b20823a6ffde1d64f6',
            'elliptic5': '026b0cb1d0413e0bb29f654ffa270323c9b7c691b0b4cf906f74a0d2c71f41e1',
            'elliptic5_noslip2': '69b1d2fdd5bff3d66e5cece2a3f3a38679222567d86558386f3268f4d28cadee',
        }
        for solver, expected in fingerprints.items():
            xml = build_xml(contact_profile=solver, gripper_collision_profile='legacy_pads',
                            object_scene='can')
            portable = xml.replace(str(MODEL_ROOT), 'ARM_ASSETS').replace(
                str(GRIPPER_ROOT), 'GRIPPER_ASSETS')
            self.assertEqual(hashlib.sha256(portable.encode()).hexdigest(), expected)

    def test_episode_geometry_selection_including_old_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = Path(tmp) / 'episode_summary.json'
            summary.write_text(json.dumps({'config': {'simulation': {}}}))
            self.assertEqual(scene_kwargs_from_episode(tmp)['gripper_collision_profile'], 'legacy_pads')
            summary.write_text(json.dumps({'config': {'simulation': {
                'gripper_collision_profile': 'cad_hulls'}}}))
            self.assertEqual(scene_kwargs_from_episode(tmp)['gripper_collision_profile'], 'cad_hulls')

    def test_every_link_has_its_own_envelope_without_gripper_self_collision(self):
        xml = ET.fromstring(build_xml())
        bodies = [b for b in xml.findall('.//body') if b.get('name', '').startswith('gripper_4c2_')]
        self.assertEqual(len(bodies), 9)
        for body in bodies:
            active = [g for g in body.findall('geom') if g.get('contype') == '4']
            self.assertEqual(len(active), 1, body.get('name'))
            # Bit 4 against bit 1 allows can/table contact, excluding other
            # gripper links and arm geoms (which use bit 2).
            self.assertEqual(active[0].get('conaffinity'), '1')
            self.assertEqual(active[0].get('type'), 'mesh')
        with self.assertRaises(ValueError):
            build_xml(gripper_collision_profile='unknown')


@unittest.skipIf(mj is None, 'requires native MuJoCo')
class PhysicalClearanceTests(unittest.TestCase):
    def test_object_center_grasp_intersects_palm_but_corrected_height_clears_it(self):
        model = mj.MjModel.from_xml_string(build_xml(object_scene='can'))
        data = mj.MjData(model)
        mj.mj_forward(model, data)
        base = model.body('gripper_4c2_base_link').id
        can = model.geom('can_geom').id
        palm = model.geom('collision_gripper_4c2_base_link').id
        adr = int(model.joint('can_free_joint').qposadr[0])
        rotation = data.xmat[base].reshape(3, 3).copy()
        origin = data.xpos[base].copy()
        for offset, lower, upper in [(0.0, -0.015, -0.013),
                                     (grasp_height_offset(0.060), 0.009, 0.011)]:
            data.qpos[adr:adr+3] = origin + rotation @ np.array([0, 0, EEF_SITE_Z+offset])
            mj.mj_forward(model, data)
            gap = mj.mj_geomDistance(model, data, can, palm, 1.0, None)
            self.assertGreater(gap, lower)
            self.assertLess(gap, upper)
            palm_contacts = [c for c in data.contact if {c.geom1, c.geom2} == {can, palm}]
            self.assertEqual(bool(palm_contacts), offset == 0)

    def test_complete_pick_place_keeps_palm_clear_and_limits_substep_penetration(self):
        from autoarm.skills import AtomicSkillExecutor
        from autoarm.tcb710_env import TCB710Env
        # Rendering is exercised by the captured verification Episode; here
        # only camera reads are stubbed so the dynamics test can run on CI.
        blank = np.zeros((128, 128, 3), dtype=np.uint8)
        with patch.object(TCB710Env, '_camera', return_value=blank):
            env = TCB710Env(camera_width=128, camera_height=128,
                            contact_profile='elliptic5_noslip2', object_scene='can')
            try:
                can = env.model.geom('can_geom').id
                palm = env.model.geom('collision_gripper_4c2_base_link').id
                original_step = mj.mj_step
                minimum_palm_gap = float('inf')
                maximum_penetration = 0.0
                touched_fingers = set()

                def monitored_step(model, data):
                    nonlocal minimum_palm_gap, maximum_penetration
                    original_step(model, data)
                    minimum_palm_gap = min(minimum_palm_gap, mj.mj_geomDistance(
                        model, data, can, palm, 2.0, None))
                    for contact in data.contact:
                        if can not in (contact.geom1, contact.geom2):
                            continue
                        other = contact.geom2 if contact.geom1 == can else contact.geom1
                        name = model.geom(int(other)).name
                        if 'gripper_4c2_' in name:
                            maximum_penetration = max(maximum_penetration, -contact.dist)
                        if name in FINGER_CONTACT_NAMES:
                            touched_fingers.add(name)

                ex = AtomicSkillExecutor(env, grasp_speed_profile='adaptive')
                with patch.object(mj, 'mj_step', side_effect=monitored_step), contextlib.redirect_stdout(io.StringIO()):
                    ex.reset()
                    for skill in ('approach', 'grasp', 'lift', 'transfer', 'lower', 'release'):
                        self.assertTrue(getattr(ex, skill)(), skill)
                # The nominal top clearance is 10 mm; transient tool/object
                # tilt during transfer reduces it. Require a real air gap.
                self.assertGreater(minimum_palm_gap, 0.001)
                self.assertLess(maximum_penetration, 0.0005)
                self.assertEqual(touched_fingers, set(FINGER_CONTACT_NAMES))
            finally:
                env.close()


if __name__ == '__main__':
    unittest.main()
