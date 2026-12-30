#!/usr/bin/env python3
"""Offline TCB710 URDF/MJCF geometry and inertial sanity report (no MuJoCo dependency)."""
import argparse
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from autoarm.tcb710_model import JOINT_NAMES, MODEL_ROOT, build_xml, _bounds
from autoarm.gripper_4c2 import (GRIPPER_ROOT, MASTER_JOINT, ALL_JOINTS,
                                FOLLOWER_JOINTS, FINGER_CONTACT_NAMES,
                                MOUNT_XYZ, MOUNT_RPY, parse_gripper)


def audit():
    urdf=ET.parse(MODEL_ROOT/'tl_tcb710.urdf').getroot()
    scene=ET.fromstring(build_xml())
    joints=[]
    warnings=[]
    for link in urdf.findall('link'):
        name=link.get('name')
        origin=link.find('inertial/origin')
        mass=float(link.find('inertial/mass').get('value'))
        xyz=[float(x) for x in origin.get('xyz').split()]
        lo,hi=_bounds(MODEL_ROOT)[name]
        outside=[max(0,lo[i]-xyz[i],xyz[i]-hi[i]) for i in range(3)]
        if max(outside)>.10:
            warnings.append({'code':'COM_OUTSIDE_MESH', 'link':name,
                             'com_xyz_m':xyz, 'outside_mesh_by_axis_m':outside,
                             'note':'As supplied in URDF. Physical realism requires review.'})
        if mass<=0:
            warnings.append({'code':'INVALID_MASS', 'link':name, 'mass':mass})
    for j in urdf.findall('joint'):
        name=j.get('name')
        lim=j.find('limit')
        lo,hi=float(lim.get('lower')),float(lim.get('upper'))
        if lo>=hi:
            warnings.append({'code':'BAD_JOINT_LIMIT','joint':name})
        joints.append({'joint':name,'axis':j.find('axis').get('xyz'),
                       'limit_rad':[lo,hi]})
        if float(lim.get('effort'))<=0 or float(lim.get('velocity'))<=0:
            warnings.append({'code':'ZERO_URDF_EFFORT_OR_VELOCITY',
                             'joint':name,'note':'Controller motor tuning uses provisional limits.'})
    gripper_links, gripper_joints = parse_gripper()
    if len(scene.findall('./equality/joint')) != len(FOLLOWER_JOINTS):
        warnings.append({'code': 'GRIPPER_MIMIC_COUNT', 'note': 'Expected five URDF mimics'})
    warnings.append({'code':'GRIPPER_FLANGE_TRANSFORM_UNCALIBRATED',
                     'mount_xyz_m':list(MOUNT_XYZ), 'mount_rpy_rad':list(MOUNT_RPY),
                     'note':'Mechanical TCB710-4C2 adapter/extrinsics not supplied; must measure.'})
    return {'robot':'TCB710','joint_count':len(joints),'links':len(urdf.findall('link')),
            'stl_mesh_count':len(list((MODEL_ROOT/'meshes').glob('*.STL'))),
            'mjcf_robot_hinge_count':len([x for x in scene.findall('.//joint') if x.get('name') in JOINT_NAMES]),
            'camera_names':[x.get('name') for x in scene.findall('.//camera')],
            'gripper_model':'4C2_URDF',
            'has_uploaded_real_gripper':True,
            'simulation_aux_gripper':False,
            'gripper_link_count':len(gripper_links),
            'gripper_revolute_joints':len(ALL_JOINTS),
            'gripper_mimic_constraints':len(FOLLOWER_JOINTS),
            'gripper_visual_meshes':len(list((GRIPPER_ROOT/'meshes').glob('*.STL'))),
            'gripper_contact_proxy_names':list(FINGER_CONTACT_NAMES),
            'gripper_mount_calibrated':False,
            'warnings':warnings,'joint_details':joints}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',help='Write JSON report to this file')
    args=parser.parse_args()
    report=audit()
    s=json.dumps(report,indent=2,ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(s+'\n',encoding='utf-8')
    print(s)
