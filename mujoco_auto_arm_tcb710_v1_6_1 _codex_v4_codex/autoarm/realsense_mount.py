"""Rigid D435i assembly from the supplied STEP and nominal RGB extrinsics."""
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

MOUNT_ROOT = Path(__file__).resolve().parents[1] / 'assets' / 'wrist_camera_mount'
PROFILE = 'realsense_d435i_step'
FRONT_PROFILE = 'realsense_d435i_front'
STEP_CAMERA_PROFILES = (PROFILE, FRONT_PROFILE)
FLANGE_FACE_Z = 0.05535


def datums():
    return json.loads((MOUNT_ROOT / 'mount_datums.json').read_text())


def camera_attrs():
    from .tcb710_model import _numbers
    d = datums()
    return {'pos': _numbers(d['rgb_camera_pos_mount_m']),
            'xyaxes': _numbers(d['camera_right_mount'] + d['camera_up_mount']),
            # Nominal D435i RGB vertical FoV; not a fitted virtual overview.
            'fovy': '42.5'}


def attach_mount(flange, assets, profile=PROFILE):
    """Return the gripper base Z after inserting the real 5 mm plate.

    Direct flange mating is modeled explicitly. The CAD lip/link7 interference
    is documented for hardware review; no invented spacer or scaled mesh is used.
    The bracket material/mass is unknown, so its envelope is massless. The camera
    uses the nominal 72 g mass from the RealSense description.
    """
    from .tcb710_model import _numbers, _quat_from_rpy
    if profile not in STEP_CAMERA_PROFILES:
        raise ValueError('Unknown STEP camera assembly: %r' % profile)
    d = datums()
    ET.SubElement(assets, 'mesh', {'name': 'realsense_mount_mesh',
        'file': str(MOUNT_ROOT / 'meshes' / 'realsense_mount.stl')})
    body = ET.SubElement(flange, 'body', {'name': 'realsense_mount',
        'pos': _numbers((0, 0, FLANGE_FACE_Z))})
    if profile == FRONT_PROFILE:
        # Clock the complete rigid STEP assembly by 90 degrees. The jaw
        # opening axis (gripper Y) then runs horizontally across the image;
        # viewing along gripper X reveals both fingers around the object.
        # Camera-to-bracket CAD datums and the gripper pose remain unchanged.
        body.set('quat', _numbers(_quat_from_rpy((0, 0, math.pi/2))))
    ET.SubElement(body, 'geom', {'name': 'visual_realsense_mount', 'type': 'mesh',
        'mesh': 'realsense_mount_mesh', 'mass': '0', 'rgba': '0.2 0.23 0.26 1',
        'contype': '0', 'conaffinity': '0', 'group': '1'})
    # A conservative hull against the environment; it is separate from the
    # unmodified concave visual mesh and does not enable adjacent self contact.
    ET.SubElement(body, 'geom', {'name': 'collision_realsense_mount', 'type': 'mesh',
        'mesh': 'realsense_mount_mesh', 'mass': '0', 'rgba': '0 0 0 0',
        'contype': '4', 'conaffinity': '1', 'group': '3'})
    axes = _numbers(d['camera_right_mount'] + d['camera_up_mount'])
    ET.SubElement(body, 'geom', {'name': 'collision_realsense_case', 'type': 'box',
        'pos': _numbers(d['camera_case_center_mount_m']), 'xyaxes': axes,
        'size': _numbers([s/2 for s in d['camera_case_size_m']]),
        'mass': '0.072', 'rgba': '0.16 0.18 0.2 1',
        'contype': '4', 'conaffinity': '1'})
    ET.SubElement(body, 'camera', {'name': 'robot0_eye_in_hand', **camera_attrs()})
    return FLANGE_FACE_Z + d['flange_plate_thickness_m']
