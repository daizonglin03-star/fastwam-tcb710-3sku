"""Offline checks that would have caught v1.5 invalid MJCF inertial syntax.

These tests do NOT replace compiling/running the model with actual MuJoCo.
"""
import hashlib
import os
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET
import numpy as np
from autoarm.gripper_4c2 import (
    GRIPPER_ROOT, PREFIX, parse_gripper, GRIPPER_CLOSED, GRIPPER_OPEN,
    MASTER_JOINT, FOLLOWER_JOINTS, FINGER_CONTACT_NAMES, ALL_JOINTS,
    GRIPPER_ACTUATOR)
from autoarm.tcb710_model import build_xml, MODEL_ROOT
from autoarm.tcb710_env import _Model


class Gripper4C2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # These historical gripper inventory/hash checks use the original scene.
        cls.xml_text=build_xml(object_scene='can')
        cls.xml=ET.fromstring(cls.xml_text)

    def test_source_inventory(self):
        links,joints=parse_gripper()
        self.assertEqual(len(links),9)
        self.assertEqual(len(joints),8)
        self.assertEqual(sum(j.get('type')=='revolute' for j in joints.values()),6)
        self.assertEqual(sum(j.get('type')=='fixed' for j in joints.values()),2)
        self.assertEqual(len(list((GRIPPER_ROOT/'meshes').glob('*.STL'))),9)
        self.assertEqual((GRIPPER_OPEN,GRIPPER_CLOSED),(0.0,0.865))

    def test_no_invalid_inertia_quaternion_fullinertia_combo(self):
        inertials=self.xml.findall('.//inertial')
        self.assertEqual(len(inertials),17)
        for node in inertials:
            self.assertIn('mass',node.attrib)
            self.assertIn('fullinertia',node.attrib)
            self.assertNotIn('quat',node.attrib)
            ixx,iyy,izz,ixy,ixz,iyz=map(float,node.get('fullinertia').split())
            tensor=np.array([[ixx,ixy,ixz],[ixy,iyy,iyz],[ixz,iyz,izz]])
            self.assertTrue(np.linalg.eigvalsh(tensor).min()>0)

    def test_gripper_true_link_geometry_and_mimic(self):
        self.assertEqual(len(self.xml.findall('.//asset/mesh')),17)
        for name in ['base_link','r_1','r_2','r_2_base','r_3','l_1','l_2','l_2_base','l_3']:
            self.assertIsNotNone(self.xml.find('.//body[@name="%s%s"]'%(PREFIX,name)))
            self.assertTrue((GRIPPER_ROOT/'meshes'/(name+'.STL')).is_file())
        self.assertIsNotNone(self.xml.find('.//joint[@name="%s"]'%MASTER_JOINT))
        followers=self.xml.findall('./equality/joint')
        self.assertEqual({j.get('joint1') for j in followers},set(FOLLOWER_JOINTS))
        self.assertTrue(all(j.get('joint2')==MASTER_JOINT for j in followers))
        self.assertTrue(all(j.get('polycoef')=='0 1 0 0 0' for j in followers))
        self.assertEqual(len(ALL_JOINTS),6)

    def test_control_compatibility(self):
        motors=self.xml.findall('./actuator/motor')
        position=self.xml.findall('./actuator/position')
        self.assertEqual(len(self.xml.findall('./actuator')),1)
        self.assertEqual(len(motors),7)
        self.assertEqual(len(position),1)
        ordered=list(self.xml.find('actuator'))
        self.assertEqual([e.tag for e in ordered], ['motor']*7 + ['position'])
        self.assertEqual(position[0].get('name'),GRIPPER_ACTUATOR)
        self.assertEqual(position[0].get('joint'),MASTER_JOINT)
        self.assertEqual(list(map(float,position[0].get('ctrlrange').split())),[0.0,0.865])
        for name in FINGER_CONTACT_NAMES:
            pad=self.xml.find('.//geom[@name="%s"]'%name)
            self.assertIsNotNone(pad,name)
            self.assertEqual(pad.get('type'),'mesh')
            self.assertEqual(pad.get('contype'),'4')
        cameras={x.get('name') for x in self.xml.findall('.//camera')}
        self.assertEqual(cameras,{'agentview','robot0_eye_in_hand'})
        self.assertIsNotNone(self.xml.find('.//site[@name="eef_site"]'))

    def test_portable_model_fingerprint_includes_new_gripper_assets(self):
        class Fake: pass
        p=_Model(Fake(),self.xml_text,MODEL_ROOT).get_xml()
        self.assertNotIn(str(MODEL_ROOT),p)
        self.assertNotIn(str(GRIPPER_ROOT.resolve()),p)
        self.assertIn('assets_sha256=',p)
        changed_file=GRIPPER_ROOT/'meshes'/'base_link.STL'
        # Hash fingerprint is built from BOTH arm and new gripper assets.
        h=hashlib.sha256()
        files=([MODEL_ROOT/'tl_tcb710.urdf',GRIPPER_ROOT/'4C2.urdf']+
               sorted((MODEL_ROOT/'meshes').glob('*.STL'))+
               sorted((GRIPPER_ROOT/'meshes').glob('*.STL')))
        for f in files:
            h.update(f.name.encode());h.update(hashlib.sha256(f.read_bytes()).digest())
        self.assertIn(h.hexdigest(),p)

    def test_4c2_visual_meshes_noncontact(self):
        geoms=self.xml.findall('.//geom[@group="1"]')
        self.assertEqual(len(geoms),17)
        self.assertTrue(all(g.get('contype')=='0' for g in geoms))
        self.assertTrue(all(g.get('conaffinity')=='0' for g in geoms))

    def test_audit_identifies_unverified_mount(self):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
        from audit_tcb710_model import audit
        r=audit()
        self.assertTrue(r['has_uploaded_real_gripper'])
        self.assertFalse(r['simulation_aux_gripper'])
        self.assertFalse(r['gripper_mount_calibrated'])
        self.assertEqual(r['gripper_mimic_constraints'],5)
        self.assertEqual(r['gripper_visual_meshes'],9)

    def test_original_tcb710_arm_preserved(self):
        links={b.get('name') for b in self.xml.findall('.//body')}
        self.assertEqual({f'tl_robot_link{i}' for i in range(8)} & links,
                         {f'tl_robot_link{i}' for i in range(8)})
        joints={j.get('name') for j in self.xml.findall('.//joint')}
        self.assertTrue({f'tl_robot_joint{i}' for i in range(1,8)} <= joints)

if __name__=='__main__':unittest.main()
