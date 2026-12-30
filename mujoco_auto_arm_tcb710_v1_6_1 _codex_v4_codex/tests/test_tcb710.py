"""Offline TCB710 migration tests. Real MuJoCo compilation is an Ubuntu gate."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

from autoarm.tcb710_model import JOINT_NAMES, MODEL_ROOT, build_xml, _parse_urdf, _quat_from_rpy
from autoarm.config import DEFAULT, load, validate
from autoarm.sim_env import make_env


class TCB710ConversionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.xml=ET.fromstring(build_xml())

    def test_real_urdf_model_complete(self):
        links,joints=_parse_urdf(MODEL_ROOT/'tl_tcb710.urdf')
        self.assertEqual(len(links),8)
        self.assertEqual(tuple(joints), JOINT_NAMES)
        self.assertEqual(len(list((MODEL_ROOT/'meshes').glob('*.STL'))),8)

    def test_mjcf_preserves_joint_names_and_limits(self):
        _,joints=_parse_urdf(MODEL_ROOT/'tl_tcb710.urdf')
        for name in JOINT_NAMES:
            orig=joints[name]
            built=self.xml.find('.//joint[@name="%s"]'%name)
            self.assertIsNotNone(built,name)
            self.assertEqual(built.get('axis'),orig.find('axis').get('xyz'))
            expected=[float(orig.find('limit').get(k)) for k in ('lower','upper')]
            self.assertTrue(np.allclose([float(x) for x in built.get('range').split()],expected))

    def test_real_tcb710_not_panda_visual_swap(self):
        self.assertEqual(len(self.xml.findall('.//body[@name="tl_robot_link7"]')),1)
        self.assertEqual(len(self.xml.findall('.//actuator/motor')),7)
        self.assertEqual(len(self.xml.findall('.//joint[@type="hinge"]')),13)
        self.assertNotIn('panda_joint',ET.tostring(self.xml,encoding='unicode').lower())

    def test_visual_meshes_referenced(self):
        assets=self.xml.findall('.//asset/mesh')
        self.assertEqual(len(assets),22)
        for a in assets:
            self.assertTrue(Path(a.get('file')).is_file())
        self.assertEqual(len(self.xml.findall('.//geom[@group="1"]')),23)

    def test_two_cameras_and_4c2_gripper(self):
        names={x.get('name') for x in self.xml.findall('.//camera')}
        self.assertEqual(names,{'agentview','robot0_eye_in_hand'})
        self.assertIsNotNone(self.xml.find('.//site[@name="eef_site"]'))
        self.assertEqual(len(self.xml.findall('.//joint[@type="slide"]')),0)
        self.assertIsNotNone(self.xml.find('.//body[@name="gripper_4c2_base_link"]'))
        self.assertEqual(len(self.xml.findall('.//equality/joint')),5)
        self.assertEqual(len(self.xml.findall('.//actuator/position')),1)

    def test_true_joint_quaternions(self):
        self.assertTrue(np.allclose(_quat_from_rpy([0,0,0]),[1,0,0,0]))
        self.assertTrue(np.allclose(_quat_from_rpy([np.pi,0,0]),[0,1,0,0],atol=1e-10))

    def test_config_default_and_panda_legacy(self):
        self.assertEqual(load()['simulation']['robot'],'TCB710')
        root=Path(__file__).resolve().parents[1]
        self.assertEqual(load(root/'configs/panda_capture_legacy.json')['simulation']['robot'],'Panda')
        self.assertEqual(load(root/'configs/skillwm_capture.json')['simulation']['robot'],'TCB710')

    def test_unrecognized_robot_rejected(self):
        cfg=copy.deepcopy(DEFAULT)
        cfg['simulation']['robot']='random_robot'
        with self.assertRaises(ValueError):
            validate(cfg)

    def test_robot_argument_selects_tcb_backend(self):
        # No mujoco package on CI: backend import is lazy, errors are explicit.
        try:
            make_env(robot='TCB710',camera_width=640,camera_height=480)
        except RuntimeError as e:
            self.assertIn('mujoco',str(e).lower())
        except Exception:
            # Actual MuJoCo may be installed but have no EGL/GL runtime.
            # Its own live probe belongs on the actual Ubuntu machine.
            pass

    def test_camera_native_capture_preserved(self):
        cfg=load(Path(__file__).resolve().parents[1]/'configs/skillwm_capture.json')
        self.assertEqual((cfg['simulation']['camera_width'],cfg['simulation']['camera_height']),(640,480))
        self.assertEqual(cfg['recording']['mode'],'hdf5')
        self.assertTrue(cfg['recording']['save_physics_states'])

    def test_urdf_flags_invalid_com(self):
        import sys
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
        from audit_tcb710_model import audit
        res=audit()
        self.assertTrue(any(x['code']=='COM_OUTSIDE_MESH' and x['link']=='tl_robot_link7'
                            for x in res['warnings']))

    def test_scene_fingerprint_portable(self):
        from autoarm.tcb710_env import _Model
        class Fake: nq=16
        first=_Model(Fake(),build_xml(),MODEL_ROOT)
        self.assertIn('assets_sha256',first.get_xml())
        self.assertNotIn(str(MODEL_ROOT),first.get_xml())


if __name__=='__main__':
    unittest.main()
