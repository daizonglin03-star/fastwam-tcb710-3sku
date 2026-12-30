"""Build a native MuJoCo MJCF robot from the *supplied* TL TCB710 URDF.

This uses real joint origins, axes, limits, inertias and all original STL visual
meshes. No Panda arm and no visual-only fake robot are involved.

The supplied 4C2 gripper URDF and meshes are attached to TCB710 link7.
The mechanical flange adapter and wrist camera are provisional and must be
checked on hardware; this model is not a verified robot calibration.
"""
from __future__ import annotations

import math
from pathlib import Path
import xml.etree.ElementTree as ET

ROBOT_NAME = 'TCB710'
JOINT_NAMES = tuple('tl_robot_joint%d' % i for i in range(1, 8))
MODEL_ROOT = Path(__file__).resolve().parent.parent / 'assets' / 'tcb710'


def _xyz(raw):
    return [float(x) for x in raw.split()]


def _numbers(values):
    return ' '.join('%0.12g' % float(v) for v in values)


def _quat_from_rpy(rpy):
    # URDF xyz fixed-axis (Rz(yaw)*Ry(pitch)*Rx(roll)), MuJoCo uses wxyz.
    r, p, y = rpy
    cr, sr = math.cos(r/2), math.sin(r/2)
    cp, sp = math.cos(p/2), math.sin(p/2)
    cy, sy = math.cos(y/2), math.sin(y/2)
    return [cy*cp*cr+sy*sp*sr, cy*cp*sr-sy*sp*cr,
            cy*sp*cr+sy*cp*sr, sy*cp*cr-cy*sp*sr]


def _parse_urdf(urdf_path):
    root = ET.parse(urdf_path).getroot()
    if root.tag != 'robot' or root.get('name') != 'tl_tcb710':
        raise ValueError('Expected exactly the supplied tl_tcb710 URDF')
    links = {node.attrib['name']: node for node in root.findall('link')}
    joints = {node.attrib['name']: node for node in root.findall('joint')}
    if set(joints) != set(JOINT_NAMES) or len(links) != 8:
        raise ValueError('TCB710 requires 8 links and precisely 7 joints')
    for i, name in enumerate(JOINT_NAMES, 1):
        node = joints[name]
        if node.attrib['type'] != 'revolute':
            raise ValueError('TCB710 requires revolute joint %s' % name)
        if node.find('parent').get('link') != 'tl_robot_link%d' % (i-1):
            raise ValueError('Unexpected TCB710 parent for %s' % name)
        if node.find('child').get('link') != 'tl_robot_link%d' % i:
            raise ValueError('Unexpected TCB710 child for %s' % name)
    return links, joints


def _add_link(parent, node, model_root, bounds=None, mesh_prefix=""):
    link_name = node.attrib['name']
    inertial = node.find('inertial')
    if inertial is None:
        raise ValueError('Missing link inertia: %s' % link_name)
    origin = inertial.find('origin')
    props = inertial.find('inertia').attrib
    # MuJoCo MJCF forbids specifying both inertial `fullinertia` AND `quat`.
    # URDF inertia is expressed in the inertial origin frame; rotate its full
    # 3x3 tensor into the link-body frame if the URDF origin has nonzero RPY.
    import numpy as np
    Ixx, Iyy, Izz, Ixy, Ixz, Iyz = [float(props[k]) for k in
                                      ('ixx','iyy','izz','ixy','ixz','iyz')]
    tensor = np.array([[Ixx,Ixy,Ixz],[Ixy,Iyy,Iyz],[Ixz,Iyz,Izz]], dtype=float)
    q = _quat_from_rpy(_xyz(origin.get('rpy','0 0 0')))
    w,x,y,z = q
    rot = np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],
                    [2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],
                    [2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])
    tensor = rot @ tensor @ rot.T
    if float(np.linalg.eigvalsh(tensor).min()) <= 0:
        raise ValueError('URDF inertia is not positive definite: '+link_name)
    ET.SubElement(parent, 'inertial', {
        'pos': origin.get('xyz','0 0 0'),
        'mass': inertial.find('mass').get('value'),
        'fullinertia': _numbers((tensor[0,0],tensor[1,1],tensor[2,2],
                                 tensor[0,1],tensor[0,2],tensor[1,2])),
    })
    visual = node.find('visual')
    if visual is None:
        raise ValueError('Missing visual mesh: %s' % link_name)
    geom = visual.find('geometry/mesh')
    mesh_file = Path(geom.get('filename')).name
    if not (model_root / 'meshes' / mesh_file).is_file():
        raise FileNotFoundError('Missing TCB710 STL: %s' % mesh_file)
    pose = visual.find('origin')
    color = visual.find('material/color')
    ET.SubElement(parent, 'geom', {
        'name': 'visual_' + mesh_prefix + link_name, 'type': 'mesh',
        'mesh': mesh_prefix + link_name,
        'pos': pose.get('xyz','0 0 0'),
        'quat': _numbers(_quat_from_rpy(_xyz(pose.get('rpy','0 0 0')))),
        'rgba': (color.get('rgba') if color is not None else '0.75 0.8 0.93 1'),
        'contype': '0', 'conaffinity': '0', 'group': '1',
    })
    # Conservative capsule/ellipsoid based on mesh AABB; not CAD-accurate
    # collision geometry. No arm self-collision in this initial adapter.
    if bounds is not None:
        lo, hi = bounds[link_name]
        center = [(a+b)/2 for a,b in zip(lo,hi)]
        extent = [b-a for a,b in zip(lo,hi)]
        rad = max(0.012, min(extent)/3)
        axis = max(range(3), key=lambda x:extent[x])
        axis_unit = [0.,0.,0.]
        axis_unit[axis] = 1.
        length = max(0.005, extent[axis] / 2 - rad)
        start = [center[i] - axis_unit[i]*length for i in range(3)]
        end = [center[i] + axis_unit[i]*length for i in range(3)]
        ET.SubElement(parent, 'geom', {
            'name': 'collision_' + link_name, 'type':'capsule',
            'fromto': _numbers(start+end), 'size':_numbers([rad]),
            'contype':'2', 'conaffinity':'1', 'rgba':'0.3 0.4 0.5 0',
            'group':'3',
        })


def _bounds(model_root):
    # Bounds computed from STL bytes only when trimesh is available.
    # The shipped limits are independently obtained from original STL geometry
    # and do not change kinematic parameters. Avoid a runtime trimesh dependency.
    return {
        'tl_robot_link0': ([-.063,-.064,0], [.06387,.064,.119]),
        'tl_robot_link1': ([-.0484,-.05481,-.00915],[.0484,.0484,.18885]),
        'tl_robot_link2': ([-.0484,-.156,-.04765],[.0484,.04837,.04973]),
        'tl_robot_link3': ([-.0414,-.04139,-.00915],[.0414,.05083,.20135]),
        'tl_robot_link4': ([-.0414,-.0414,-.04017],[.0414,.1645,.0456]),
        'tl_robot_link5': ([-.0354,-.04614,-.00915],[.0354,.0354,.14835]),
        'tl_robot_link6': ([-.0354,-.1045,-.04116],[.0354,.0354,.03956]),
        'tl_robot_link7': ([-.03539,-.03539,-.00915],[.03539,.03539,.05535]),
    }


def build_xml(root_dir=MODEL_ROOT, *, contact_profile="baseline", wrist_camera_profile='legacy',
              gripper_collision_profile='cad_hulls', external_camera_profile='legacy',
              object_scene='products', environment_profile='legacy'):
    from .product_assets import OBJECT_SCENES
    from .dining_scene import ENVIRONMENT_PROFILES
    if environment_profile not in ENVIRONMENT_PROFILES:
        raise ValueError('Unknown environment profile: %r' % environment_profile)
    if object_scene not in OBJECT_SCENES:
        raise ValueError('Unknown object scene: %r' % object_scene)
    root_dir = Path(root_dir).resolve()
    links, joints = _parse_urdf(root_dir / 'tl_tcb710.urdf')
    muj = ET.Element('mujoco', {'model':'tcb710_pick_place_can'})
    ET.SubElement(muj, 'compiler', {'angle':'radian', 'coordinate':'local'})
    from .contact_profiles import solver_options
    option = {'timestep':'0.0025', 'gravity':'0 0 -9.81',
              'integrator':'implicitfast', 'iterations':'40'}
    option.update(solver_options(contact_profile))
    ET.SubElement(muj, 'option', option)
    ET.SubElement(muj, 'size', {'njmax':'2000','nconmax':'300'})
    ET.SubElement(muj, 'visual', {})
    assets = ET.SubElement(muj, 'asset')
    for i in range(8):
        n = 'tl_robot_link%d'%i
        ET.SubElement(assets,'mesh',{'name':n, 'file':str(root_dir/'meshes'/(n+'.STL'))})
    world = ET.SubElement(muj,'worldbody')
    ET.SubElement(world, 'light', {'pos':'0 0 2.8','dir':'0 0 -1','directional':'true'})
    ET.SubElement(world,'geom',{'name':'ground','type':'plane','size':'2 2 0.1',
                                'pos':'0 0 0', 'rgba':'0.80 0.82 0.83 1'})
    # Table surface z = 0.74, consistent with bin floor and can initial pose.
    ET.SubElement(world,'geom',{'name':'table','type':'box','pos':'0.10 0 0.70',
                                'size':'0.70 0.65 0.04',
                                'rgba':'0.58 0.55 0.50 1',
                                'friction':'1.5 0.01 0.001'})
    # Keep the blue source marker. The former green target marker is replaced
    # by the basket itself in the current products scene.
    marker_names = [('source', -0.27)] if object_scene == 'products' else [('source', -0.27), ('target', 0.27)]
    for name, y in marker_names:
        ET.SubElement(world,'site', {'name':name+'_bin_site',
                                    'pos':_numbers([.17,y,.742]),
                                    'size':'0.11 0.14 0.001', 'type':'box',
                                    'rgba':'0.2 0.65 0.25 0.3' if name=='target' else '0.2 0.3 0.65 0.3'})
    from .external_camera import external_camera_attrs
    ET.SubElement(world, 'camera', external_camera_attrs(external_camera_profile))
    base = ET.SubElement(world,'body',{'name':'tl_robot_link0', 'pos':'-0.16 0 0.74'})
    for i in range(8):
        link = links['tl_robot_link%d'%i]
        if i:
            j=joints['tl_robot_joint%d'%i]
            orig=j.find('origin')
            base=ET.SubElement(base,'body',{
                'name':'tl_robot_link%d'%i,
                'pos':orig.get('xyz','0 0 0'),
                'quat':_numbers(_quat_from_rpy(_xyz(orig.get('rpy','0 0 0')))),
            })
            lim=j.find('limit')
            ET.SubElement(base,'joint',{
                'name':'tl_robot_joint%d'%i,'type':'hinge',
                'axis':j.find('axis').get('xyz'),
                'range':lim.get('lower')+' '+lim.get('upper'),
                'limited':'true', 'damping':'0.5', 'armature':'0.008',
            })
        _add_link(base, link, root_dir, _bounds(root_dir))
    # One actuator container, 7 ARM torque controls first (indices 0..6).
    # The gripper adapter APPENDS one position control at index 7 to retain
    # the established [dx,dy,dz,dRx,dRy,dRz,gripper] action contract.
    ET.SubElement(muj,'equality')
    actuators=ET.SubElement(muj,'actuator')
    for name in JOINT_NAMES:
        ET.SubElement(actuators,'motor',{'name':'torque_'+name,
                                         'joint':name,'gear':'1',
                                         'ctrllimited':'true','ctrlrange':'-45 45'})
    # Attach the user-supplied 4C2 1-DOF, 6-hinge/mimic articulated gripper.
    # Individual CAD link hulls include palm/linkage contact as well as fingers.
    from .gripper_4c2 import attach_gripper, GRIPPER_ROOT
    attach_gripper(base, muj, assets, root_dir=GRIPPER_ROOT,
                   wrist_camera_profile=wrist_camera_profile,
                   gripper_collision_profile=gripper_collision_profile)
    if object_scene == 'products':
        from .product_assets import add_products
        add_products(world, assets)
        from .rattan_basket_assets import add_rattan_basket
        add_rattan_basket(world, assets)
        from .chair_assets import add_chairs
        add_chairs(world, assets)
    else:
        # Historical Episodes require this exact geometry and XML ordering.
        can = ET.SubElement(world, 'body',{'name':'Can','pos':'0.17 -0.27 0.8005'})
        ET.SubElement(can,'freejoint',{'name':'can_free_joint'})
        ET.SubElement(can,'geom',{'name':'can_geom','type':'cylinder',
                                  'size':'0.026 0.060','mass':'0.12',
                                  'friction':'2.5 0.04 0.003','rgba':'0.8 0.15 0.12 1',
                                  'contype':'1','conaffinity':'7'})
    if environment_profile == 'warm_dining':
        from .dining_scene import add_warm_dining
        add_warm_dining(muj, world, assets)
    # Write in deterministic order for repeatable replay model signatures.
    return ET.tostring(muj, encoding='unicode')


def save_scene(path, root_dir=MODEL_ROOT):
    out=Path(path)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(build_xml(root_dir),encoding='utf-8')
    return out


def scene_kwargs_from_episode(episode_dir):
    """Select the recorded geometry, solver and camera, including old Episodes."""
    import json
    summary = json.loads((Path(episode_dir) / 'episode_summary.json').read_text(encoding='utf-8'))
    sim = summary.get('config', {}).get('simulation', {})
    return {
        'contact_profile': sim.get('contact_profile', 'baseline'),
        'wrist_camera_profile': sim.get('wrist_camera_profile', 'legacy'),
        'external_camera_profile': sim.get('external_camera_profile', 'legacy'),
        'gripper_collision_profile': sim.get('gripper_collision_profile', 'legacy_pads'),
        'object_scene': sim.get('object_scene', 'can'),
        'environment_profile': sim.get('environment_profile', 'legacy'),
    }
