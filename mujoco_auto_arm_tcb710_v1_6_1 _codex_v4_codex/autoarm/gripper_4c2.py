"""4C2 URDF -> MuJoCo dynamic gripper attachment for the TCB710 flange.

Source: user-supplied 4C2/urdf/4C2.urdf and 9 matching meshes.
The URDF has one actuated revolute joint and FIVE equal-angle mimic joints.
MuJoCo cannot import URDF <mimic/> tags by itself: generate five joint
polynomial equality constraints rather than deleting the real linkage.

The TCB710-to-4C2 adapter transform is not supplied in either URDF; the
mount_xyz/quat below is an explicit provisional assumption to calibrate.
Contact envelopes use a convex hull per CAD link, separate from visual geoms.
The old two-box model is retained only for historical Episode replay.
The EG2-4CX STEP file is kept as reference, NOT treated as the 4C2 URDF.
"""
from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET
from .realsense_mount import STEP_CAMERA_PROFILES

GRIPPER_ROOT = Path(__file__).resolve().parents[1] / 'assets' / 'gripper_4c2'
PREFIX = 'gripper_4c2_'
MASTER_JOINT = PREFIX + 'gripper_joint'
FOLLOWER_JOINTS = tuple(PREFIX + n for n in (
    'r_3_joint','l_1_joint','l_3_joint','r_2_joint','l_2_joint'))
ALL_JOINTS = (MASTER_JOINT,) + FOLLOWER_JOINTS
GRIPPER_OPEN = 0.0
GRIPPER_CLOSED = 0.865
GRIPPER_ACTUATOR = PREFIX + 'drive'
FINGER_CONTACT_NAMES = (PREFIX + 'r_contact', PREFIX + 'l_contact')
MOUNT_XYZ = (0.0, 0.0, 0.055)  # provisional flange adapter offset, meters
MOUNT_RPY = (0.0, 0.0, 0.0)    # provisional adapter rotation, radians
GRIPPER_COLLISION_PROFILES = ('legacy_pads', 'cad_hulls')
EEF_SITE_Z = 0.143
# Maximum +Z of base_link.STL, measured in the gripper base frame (meters).
PALM_MAX_Z = 0.097
PALM_CLEARANCE = 0.010


def normalize_collision_profile(profile):
    if profile not in GRIPPER_COLLISION_PROFILES:
        raise ValueError('Unknown 4C2 collision profile %r; choose from %s' %
                         (profile, GRIPPER_COLLISION_PROFILES))
    return profile


def grasp_height_offset(object_half_height):
    """Raise a downward side grasp so the object top clears the palm."""
    return max(0.0, float(object_half_height) + PALM_CLEARANCE -
               (EEF_SITE_Z - PALM_MAX_Z))


def _add_cad_collision(body, link_name):
    # MuJoCo mesh collision uses the CONVEX HULL of each individual link.
    # Never take a hull of the assembled gripper: that would fill the jaw gap.
    name = (PREFIX + link_name[0] + '_contact' if link_name in ('r_3', 'l_3')
            else 'collision_' + PREFIX + link_name)
    visual = body.find('geom[@name="visual_%s%s"]' % (PREFIX, link_name))
    ET.SubElement(body, 'geom', {
        'name': name, 'type': 'mesh', 'mesh': visual.get('mesh'),
        'pos': visual.get('pos'), 'quat': visual.get('quat'),
        'mass': '0', 'friction': '2 0.02 0.002',
        'contype': '4', 'conaffinity': '1', 'group': '3',
        'rgba': '0.1 0.12 0.16 0',
        # Use this link's contact parameters instead of averaging the short
        # time constant with the can's softer default (20 ms).
        'priority': '1',
        'solref': '0.005 1', 'solimp': '0.95 0.99 0.001',
    })


WRIST_CAMERA_PROFILES = ('legacy', 'gripper_wide', 'gripper_upright') + STEP_CAMERA_PROFILES
# Camera positions/targets are in the 4C2 base_link frame (meters).
# The center of the fingertip contact region is at roughly +0.14m on base Z.
# Chosen side-rear position keeps BOTH distal jaws in the 640x480 picture at
# open, preloaded and closed angles. This is a virtual sensor, not hardware CAD.
GRIPPER_WIDE_POS = (0.070, -0.080, 0.045)
GRIPPER_WIDE_LOOK_AT = (0.000, 0.000, 0.158)
GRIPPER_WIDE_FOVY = 80.0

# Provisional virtual FRONT view, aligned with the hanging gripper's world-up
# direction during the standard downward PickPlaceCan orientation.  The 4C2
# base local +Z aims DOWN in the initial TCB710 / standard PickPlaceCan pose,
# so keeping local +Z as image-up produces an upside-down/low diagonal view.
# Mount on the +X side of 4C2; look straight across the two symmetric fingers.
GRIPPER_UPRIGHT_POS = (0.210, 0.000, 0.020)
GRIPPER_UPRIGHT_LOOK_AT = (0.000, 0.000, 0.095)
GRIPPER_UPRIGHT_FOVY = 78.0
GRIPPER_UPRIGHT_UP_HINT = (0.0, 0.0, -1.0)


def _camera_xyaxes_look_at(position, target, up_hint=(0.0, 0.0, 1.0)):
    """MuJoCo xyaxes for a camera whose local -Z axis looks at target.

    The third argument picks the image-up reference in the 4C2 base frame.
    The older gripper_wide preset keeps +Z image-up *unchanged*.  The new
    upright preset uses -Z image-up for a downward-pointing tool.  It is a
    rigid wrist camera, NOT a world-upright stabilized virtual camera.
    Pure Python: scene generation must not acquire a NumPy dependency.
    """
    import math

    def normal(v):
        norm = math.sqrt(sum(x*x for x in v))
        if norm < 1e-9:
            raise ValueError('Degenerate wrist-camera frame')
        return tuple(x/norm for x in v)

    def cross(a, b):
        return (a[1]*b[2] - a[2]*b[1],
                a[2]*b[0] - a[0]*b[2],
                a[0]*b[1] - a[1]*b[0])

    forward = normal(tuple(b-a for a,b in zip(position, target)))
    right = normal(cross(forward, up_hint))
    up = normal(cross(right, forward))
    return ' '.join('%.12g' % n for n in (*right, *up))


def wrist_camera_attrs(profile='legacy'):
    """Camera pose in its parent: gripper for virtual views, mount for STEP.

    Virtual profiles change optics only. The STEP profile also inserts a real
    bracket/camera body and moves the gripper by the installation-plate thickness.
    """
    if profile in STEP_CAMERA_PROFILES:
        from .realsense_mount import camera_attrs
        return camera_attrs()
    if profile == 'legacy':
        return {'pos': '0 -0.015 0.102',
                'xyaxes': '1 0 0 0 -1 0', 'fovy': '68'}
    if profile == 'gripper_wide':
        return {'pos': ' '.join('%.12g' % v for v in GRIPPER_WIDE_POS),
                'xyaxes': _camera_xyaxes_look_at(GRIPPER_WIDE_POS, GRIPPER_WIDE_LOOK_AT),
                'fovy': '%.12g' % GRIPPER_WIDE_FOVY}
    if profile == 'gripper_upright':
        return {'pos': ' '.join('%.12g' % v for v in GRIPPER_UPRIGHT_POS),
                'xyaxes': _camera_xyaxes_look_at(
                    GRIPPER_UPRIGHT_POS, GRIPPER_UPRIGHT_LOOK_AT,
                    GRIPPER_UPRIGHT_UP_HINT),
                'fovy': '%.12g' % GRIPPER_UPRIGHT_FOVY}
    raise ValueError('Unknown wrist camera profile %r; choose from %s' %
                     (profile, WRIST_CAMERA_PROFILES))


def parse_gripper(root_dir=GRIPPER_ROOT):
    root_dir = Path(root_dir)
    root = ET.parse(root_dir / '4C2.urdf').getroot()
    if root.tag != 'robot' or root.get('name') != '4C2':
        raise ValueError('Expected user-supplied 4C2 URDF')
    links = {x.get('name'): x for x in root.findall('link')}
    joints = {x.get('name'): x for x in root.findall('joint')}
    required_links = {'base_link', 'r_1', 'r_3', 'l_1', 'l_3',
                      'r_2_base', 'r_2', 'l_2_base', 'l_2'}
    required_joints = {'gripper_joint', 'r_3_joint', 'l_1_joint',
                       'l_3_joint', 'r_2_base_joint', 'r_2_joint',
                       'l_2_base_joint', 'l_2_joint'}
    if set(links) != required_links or set(joints) != required_joints:
        raise ValueError('Unexpected 4C2 URDF joint/link inventory')
    children = set()
    for name, j in joints.items():
        parent = j.find('parent').get('link')
        child = j.find('child').get('link')
        if parent not in links or child not in links or child == 'base_link' or child in children:
            raise ValueError('Invalid 4C2 joint tree: ' + name)
        children.add(child)
        if j.get('type') not in ('revolute', 'fixed'):
            raise ValueError('Unknown 4C2 joint type: ' + name)
        if j.get('type') == 'revolute' and name != 'gripper_joint':
            mimic = j.find('mimic')
            if (mimic is None or mimic.get('joint') != 'gripper_joint' or
                abs(float(mimic.get('multiplier', '1'))-1.0) > 1e-10 or
                abs(float(mimic.get('offset', '0'))) > 1e-10):
                raise ValueError('Unsupported 4C2 mimic relation: ' + name)
    if children != (required_links - {'base_link'}):
        raise ValueError('4C2 linkage is not a rooted URDF tree')
    if not (GRIPPER_ROOT / 'meshes' / 'base_link.STL').is_file():
        raise FileNotFoundError('4C2 mesh assets missing')
    return links, joints


def attach_gripper(flange, mujoco_xml, asset_parent, *, root_dir=GRIPPER_ROOT,
                   wrist_camera_profile='legacy', gripper_collision_profile='cad_hulls'):
    """Append REAL URDF visual/dynamic linkage and 1-DOF actuation.

    Returns the 4C2 base body XML node. The arm stays 7 joints; gripper adds
    6 hinge coordinates coupled via equality, with a single driver actuator.
    """
    from .tcb710_model import _numbers, _quat_from_rpy, _xyz, _add_link
    root_dir = Path(root_dir).resolve()
    normalize_collision_profile(gripper_collision_profile)
    links, joints = parse_gripper(root_dir)
    for name in sorted(links):
        path = root_dir / 'meshes' / (name + '.STL')
        if not path.is_file():
            raise FileNotFoundError('Missing 4C2 CAD mesh: ' + str(path))
        ET.SubElement(asset_parent, 'mesh', {
            'name': PREFIX + name, 'file': str(path),
        })
    mount_xyz = MOUNT_XYZ
    if wrist_camera_profile in STEP_CAMERA_PROFILES:
        from .realsense_mount import attach_mount
        mount_xyz = (0.0, 0.0, attach_mount(flange, asset_parent, wrist_camera_profile))
    base = ET.SubElement(flange, 'body', {
        'name': PREFIX + 'base_link',
        'pos': _numbers(mount_xyz),
        'quat': _numbers(_quat_from_rpy(MOUNT_RPY)),
    })
    _add_link(base, links['base_link'], root_dir, mesh_prefix=PREFIX)
    if gripper_collision_profile == 'cad_hulls':
        _add_cad_collision(base, 'base_link')
    # Give the EEF its actual working position at the fingertip level, instead
    # of the robot flange; do not change public [XYZ + quaternion] semantics.
    ET.SubElement(base, 'site', {
        'name': 'eef_site', 'pos': _numbers((0, 0, EEF_SITE_Z)), 'size': '0.003',
        'rgba': '1 0.7 0 1',
    })
    # Camera is not provided in the supplied 4C2 URDF.  Keep BOTH the exact
    # historical v1.6.8 view and a new side-rear overview of BOTH finger pads.
    # The virtual camera is not a verified physical camera-bracket calibration.
    if wrist_camera_profile not in STEP_CAMERA_PROFILES:
        attrs = wrist_camera_attrs(wrist_camera_profile)
        ET.SubElement(base, 'camera', {'name': 'robot0_eye_in_hand', **attrs})

    children = {}
    for joint in joints.values():
        children.setdefault(joint.find('parent').get('link'), []).append(joint)

    def visit(parent_node, parent_name):
        for joint in children.get(parent_name, []):
            child_name = joint.find('child').get('link')
            origin = joint.find('origin')
            body = ET.SubElement(parent_node, 'body', {
                'name': PREFIX + child_name,
                'pos': origin.get('xyz', '0 0 0'),
                'quat': _numbers(_quat_from_rpy(_xyz(origin.get('rpy', '0 0 0')))),
            })
            if joint.get('type') == 'revolute':
                lim = joint.find('limit')
                ET.SubElement(body, 'joint', {
                    'name': PREFIX + joint.get('name'),
                    'type': 'hinge',
                    'axis': joint.find('axis').get('xyz'),
                    'range': lim.get('lower') + ' ' + lim.get('upper'),
                    'limited': 'true', 'damping': '0.025',
                    'armature': '0.00005',
                })
            # For fixed connections, carry original URDF inertial and geometry.
            _add_link(body, links[child_name], root_dir, mesh_prefix=PREFIX)
            if gripper_collision_profile == 'cad_hulls':
                _add_cad_collision(body, child_name)
            elif child_name in ('r_3', 'l_3'):
                # Exact historical two-box geometry for old Episode hashes.
                sign = 1 if child_name == 'r_3' else -1
                ET.SubElement(body, 'geom', {
                    'name': PREFIX + child_name[0] + '_contact',
                    'type': 'box',
                    'pos': _numbers((0.017, sign * 0.012, 0.009)),
                    'size': '0.012 0.004 0.009',
                    'mass': '0', 'friction': '2 0.02 0.002',
                    'rgba': '0.1 0.12 0.16 1',
                    'contype': '4', 'conaffinity': '1',
                })
            visit(body, child_name)
    visit(base, 'base_link')

    eq = mujoco_xml.find('equality')
    if eq is None:
        eq = ET.SubElement(mujoco_xml, 'equality')
    for follower in FOLLOWER_JOINTS:
        ET.SubElement(eq, 'joint', {
            'name': follower + '_mimic', 'joint1': follower,
            'joint2': MASTER_JOINT, 'polycoef': '0 1 0 0 0',
            'solref': '0.01 1',
        })
    actuators = mujoco_xml.find('actuator')
    if actuators is None:
        actuators = ET.SubElement(mujoco_xml, 'actuator')
    ET.SubElement(actuators, 'position', {
        'name': GRIPPER_ACTUATOR,
        'joint': MASTER_JOINT,
        'kp': '15', 'kv': '0.5',
        'ctrllimited': 'true',
        'ctrlrange': _numbers((GRIPPER_OPEN, GRIPPER_CLOSED)),
        'forcelimited': 'true', 'forcerange': '-1.5 1.5',
    })
    return base
