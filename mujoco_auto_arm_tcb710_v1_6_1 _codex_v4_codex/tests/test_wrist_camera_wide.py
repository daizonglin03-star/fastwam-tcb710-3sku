"""Camera-only regression tests that do not require native MuJoCo."""
from __future__ import annotations
import copy
import math
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

from autoarm.config import load, validate
from autoarm.gripper_4c2 import (
    WRIST_CAMERA_PROFILES, GRIPPER_WIDE_LOOK_AT, GRIPPER_WIDE_POS,
    wrist_camera_attrs,
)
from autoarm.tcb710_model import build_xml
from scripts.wrist_camera_preview import check_camera_only_diff, _interesting_steps


def camera(xml):
    c=ET.fromstring(xml).find('.//camera[@name="robot0_eye_in_hand"]')
    assert c is not None
    return c.attrib


class CameraWideTests(unittest.TestCase):
    def test_proven_legacy_pose_unchanged(self):
        attrs=camera(build_xml(contact_profile='elliptic5_noslip2'))
        self.assertEqual(attrs['pos'],'0 -0.015 0.102')
        self.assertEqual(attrs['xyaxes'],'1 0 0 0 -1 0')
        self.assertEqual(attrs['fovy'],'68')

    def test_new_camera_changes_nothing_else_in_scene(self):
        for contact in ('baseline','elliptic5','elliptic5_noslip2'):
            legacy=build_xml(contact_profile=contact,wrist_camera_profile='legacy')
            wide=build_xml(contact_profile=contact,wrist_camera_profile='gripper_wide')
            check_camera_only_diff(legacy,wide)
            self.assertNotEqual(camera(legacy),camera(wide))
            old=ET.fromstring(legacy)
            new=ET.fromstring(wide)
            self.assertEqual(len(old.findall('.//camera')),len(new.findall('.//camera')))
            self.assertEqual(len(old.findall('.//joint')),len(new.findall('.//joint')))
            self.assertEqual(len(old.findall('.//actuator/*')),len(new.findall('.//actuator/*')))
            self.assertEqual(len(old.findall('.//geom')),len(new.findall('.//geom')))

    def test_wide_camera_aims_forward_to_both_fingers(self):
        v=wrist_camera_attrs('gripper_wide')
        import numpy as np
        x,y=np.array([float(q) for q in v['xyaxes'].split()]).reshape(2,3)
        for a in (x,y):
            self.assertAlmostEqual(float(np.linalg.norm(a)),1.0,places=8)
        self.assertAlmostEqual(float(x@y),0.,places=8)
        forward=-np.cross(x,y)  # MuJoCo camera views local -Z
        target=np.array(GRIPPER_WIDE_LOOK_AT)-np.array(GRIPPER_WIDE_POS)
        target=target/np.linalg.norm(target)
        self.assertGreater(float(forward@target),0.9999999)
        self.assertTrue(70.0<=float(v['fovy'])<=100.0)
        self.assertGreater(GRIPPER_WIDE_POS[0]**2+GRIPPER_WIDE_POS[1]**2,.005)

    def test_profile_validated_and_legacy_default(self):
        base=load(Path(__file__).resolve().parents[1]/'configs/skillwm_capture_fast.json')
        self.assertEqual(base['simulation']['wrist_camera_profile'],'legacy')
        other=load(Path(__file__).resolve().parents[1]/'configs/skillwm_capture_fast_wrist_wide.json')
        self.assertEqual(other['simulation']['wrist_camera_profile'],'gripper_wide')
        self.assertEqual(other['motion'],base['motion'])
        self.assertEqual(other['recording'],base['recording'])
        for k in ('simulation','motion','recording','task'):
            if k == 'simulation':
                a={q:v for q,v in base[k].items() if q!='wrist_camera_profile'}
                b={q:v for q,v in other[k].items() if q!='wrist_camera_profile'}
            else:
                a,b=base[k],other[k]
            self.assertEqual(a,b)
        wrong=copy.deepcopy(other)
        wrong['simulation']['wrist_camera_profile']='unrecognized'
        with self.assertRaises(ValueError):
            validate(wrong)
        wrong=copy.deepcopy(other)
        wrong['simulation']['robot']='Panda'
        with self.assertRaises(ValueError):
            validate(wrong)

    def test_reject_non_camera_geometry_delta(self):
        old=build_xml()
        new=build_xml().replace('friction="2 0.02 0.002"','friction="4 0.02 0.002"')
        self.assertNotEqual(old,new)
        with self.assertRaises(RuntimeError):
            check_camera_only_diff(old,new)

    def test_preselect_episode_keyframes(self):
        with tempfile.TemporaryDirectory() as tmp:
            ep=Path(tmp)
            (ep/'skill_timeline.csv').write_text(
                'name,start_step,end_step\nAPPROACH,0,49\nGRASP,49,184\n'
                'LIFT,184,229\nTRANSFER,229,344\nRELEASE,374,458\n',encoding='utf-8')
            steps=_interesting_steps(ep,458)
            self.assertEqual(steps,sorted(set(steps)))
            self.assertIn(49,steps)
            self.assertIn(184,steps)
            self.assertIn(229,steps)
            self.assertIn(458,steps)


if __name__=='__main__':
    unittest.main()
