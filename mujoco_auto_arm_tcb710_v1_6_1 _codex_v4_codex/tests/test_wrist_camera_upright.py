"""Regression: upright wrist camera is strictly optical, not dynamic."""
from __future__ import annotations
import json,unittest
import numpy as np
from pathlib import Path
import xml.etree.ElementTree as ET
from autoarm.config import load
from autoarm.gripper_4c2 import (
    GRIPPER_UPRIGHT_LOOK_AT,GRIPPER_UPRIGHT_POS,
    wrist_camera_attrs,WRIST_CAMERA_PROFILES,
)
from autoarm.tcb710_model import build_xml
from scripts.inspect_4c2_collisions import inventory
from scripts.wrist_camera_preview import check_camera_only_diff
ROOT=Path(__file__).resolve().parents[1]


def cam(xml):
    node=ET.fromstring(xml).find('.//camera[@name="robot0_eye_in_hand"]')
    assert node is not None
    return node.attrib


class UprightCameraTest(unittest.TestCase):
    def test_new_camera_points_towards_fingertip_with_world_up(self):
        self.assertIn('gripper_upright',WRIST_CAMERA_PROFILES)
        c=wrist_camera_attrs('gripper_upright')
        x,y=np.asarray([float(t) for t in c['xyaxes'].split()]).reshape(2,3)
        forward=-np.cross(x,y)
        ray=np.asarray(GRIPPER_UPRIGHT_LOOK_AT)-np.asarray(GRIPPER_UPRIGHT_POS)
        ray/=np.linalg.norm(ray)
        self.assertAlmostEqual(float(x@y),0,places=9)
        self.assertAlmostEqual(float(x@x),1,places=9)
        self.assertAlmostEqual(float(y@y),1,places=9)
        self.assertGreater(float(forward@ray),0.999999)
        self.assertGreater(float(y@np.asarray([0,0,-1])),0.90)
        self.assertAlmostEqual(float(GRIPPER_UPRIGHT_POS[1]),0.0)
        self.assertTrue(70<=float(c['fovy'])<=85)

    def test_all_existing_cameras_keep_exact_attributes(self):
        self.assertEqual(wrist_camera_attrs('legacy'),
            {'pos':'0 -0.015 0.102','xyaxes':'1 0 0 0 -1 0','fovy':'68'})
        self.assertEqual(wrist_camera_attrs('gripper_wide'),
            {'pos':'0.07 -0.08 0.045',
             'xyaxes':'0.752576694707 0.658504607869 -0 0.479632096879 -0.548150967862 0.685188709828',
             'fovy':'80'})

    def test_camera_only_change_for_all_contact_solver_variants(self):
        for profile in ('baseline','elliptic5','elliptic5_noslip2'):
            legacy=build_xml(contact_profile=profile,wrist_camera_profile='legacy')
            wide=build_xml(contact_profile=profile,wrist_camera_profile='gripper_wide')
            new=build_xml(contact_profile=profile,wrist_camera_profile='gripper_upright')
            check_camera_only_diff(legacy,new)
            check_camera_only_diff(wide,new)
            self.assertNotEqual(cam(wide),cam(new))
            self.assertEqual(len(ET.fromstring(wide).findall('.//geom')),
                             len(ET.fromstring(new).findall('.//geom')))

    def test_standalone_fast_config_only_camera_diff(self):
        old=load(ROOT/'configs/skillwm_capture_fast_wrist_wide.json')
        new=load(ROOT/'configs/skillwm_capture_fast_wrist_upright.json')
        self.assertEqual(old['simulation']['wrist_camera_profile'],'gripper_wide')
        self.assertEqual(new['simulation']['wrist_camera_profile'],'gripper_upright')
        old['simulation']['wrist_camera_profile']='gripper_upright'
        self.assertEqual(old,new)

    def test_collision_inventory_for_both_geometry_versions(self):
        inv=inventory(build_xml(wrist_camera_profile='gripper_upright'))
        self.assertEqual(inv['visual_4c2_mesh_count'],9)
        self.assertTrue(inv['visual_geoms_disable_collision'])
        self.assertEqual(inv['active_pad_proxy_count'],2)
        self.assertEqual(len(inv['other_4c2_collision_geoms']),7)
        old=inventory(build_xml(gripper_collision_profile='legacy_pads'))
        self.assertEqual(old['other_4c2_collision_geoms'],[])
        self.assertEqual(old['active_pad_proxy_types'],['box','box'])


if __name__=='__main__':unittest.main()
