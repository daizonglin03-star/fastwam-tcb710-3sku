#!/usr/bin/env python3
"""Convert the supplied 435i bracket STEP and extract its mechanical datums.

Requires gmsh and trimesh only when rebuilding the checked-in mesh. STEP
entity references below identify measured features in this specific drawing;
they are checked by type and dimensions before exporting anything.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

import numpy as np


def extract_datums(source):
    text = Path(source).read_text()
    entities = {int(i): value for i, value in re.findall(r'#(\d+)\s*=\s*(.*?);', text, re.S)}

    def vector(index):
        value = entities[index]
        coords = re.search(r'\(\s*[^,]*,\s*\(([^)]+)\)', value)
        return np.array([float(v) for v in coords[1].split(',')])

    def surface(index, kind):
        value = entities[index]
        if not value.startswith(kind + '('):
            raise ValueError('STEP feature #%d must be %s' % (index, kind))
        axis = int(re.search(r'#(\d+)', value)[1])
        refs = [int(i) for i in re.findall(r'#(\d+)', entities[axis])]
        return vector(refs[0]), vector(refs[1])

    def unit(v):
        return v / np.linalg.norm(v)

    # The plate's robot-side face and its 49 mm pitch-circle mounting holes.
    origin, z_axis = surface(92, 'PLANE')
    lower, _ = surface(96, 'PLANE')
    hole_a, _ = surface(1859, 'CYLINDRICAL_SURFACE')
    hole_b, _ = surface(1860, 'CYLINDRICAL_SURFACE')
    x_axis = unit(hole_b-hole_a)
    z_axis = unit(z_axis)
    y_axis = unit(np.cross(z_axis, x_axis))
    x_axis = unit(np.cross(y_axis, z_axis))
    rotation = np.stack((x_axis, y_axis, z_axis))
    thickness_mm = float((lower-origin) @ z_axis)
    if not 4.99 < thickness_mm < 5.01:
        raise ValueError('Unexpected flange plate thickness')

    # 45 mm rear mounting-hole pair; use the actual camera-side plate face.
    screw_a, _ = surface(1900, 'CYLINDRICAL_SURFACE')
    screw_b, _ = surface(1901, 'CYLINDRICAL_SURFACE')
    # #121 is the gripper-facing OUTER surface of the 4 mm camera plate.
    # STEP plane-axis direction is a surface parametrization, not an outward
    # solid normal. #122's axis points toward the gripper but into the plate;
    # use that direction with #121's actual mating position.
    face_point, _ = surface(121, 'PLANE')
    back_point, forward = surface(122, 'PLANE')
    forward = unit(forward)
    camera_plate_mm = float((face_point-back_point) @ forward)
    if not 3.99 < camera_plate_mm < 4.01:
        raise ValueError('Unexpected camera plate thickness')
    right = unit(screw_a-screw_b)
    up = unit(np.cross(-forward, right))
    right = unit(np.cross(up, -forward))
    spacing_mm = float(np.linalg.norm(screw_a-screw_b))
    if not 44.99 < spacing_mm < 45.01:
        raise ValueError('Unexpected camera screw spacing')
    rear_center = (screw_a+screw_b)/2
    rear_center += forward * float((face_point-rear_center) @ forward)
    # RealSense's nominal D435/D435i URDF: RGB is 32.5 mm left of the
    # housing center and its nominal optical plane is 20.75 mm from the rear.
    # STEP contains the BRACKET, so these optical offsets are model values,
    # not an optical calibration encoded in the user's drawing.
    rgb = rear_center + forward*20.75 - right*32.5
    case_center = rear_center + forward*12.525

    def point(v):
        return (rotation @ (v-origin) * 0.001).tolist()

    return {
        'source_step_sha256': hashlib.sha256(Path(source).read_bytes()).hexdigest(),
        'step_length_unit': 'millimeter',
        'mount_frame_origin_step_mm': origin.tolist(),
        'step_to_mount_rotation': rotation.tolist(),
        'flange_plate_thickness_m': thickness_mm*0.001,
        'flange_bolt_pitch_circle_m': 0.049,
        'camera_rear_screw_spacing_m': spacing_mm*0.001,
        'camera_plate_thickness_m': camera_plate_mm*0.001,
        'camera_rear_mount_center_m': point(rear_center),
        'rgb_camera_pos_mount_m': point(rgb),
        'camera_case_center_mount_m': point(case_center),
        'camera_right_mount': (rotation @ right).tolist(),
        'camera_up_mount': (rotation @ up).tolist(),
        'camera_forward_mount': (rotation @ forward).tolist(),
        'camera_case_size_m': [0.090, 0.025, 0.02505],
        'optical_offsets_source': 'https://github.com/realsenseai/realsense-ros/blob/ros2-master/realsense2_description/urdf/_d435.urdf.xacro',
        'optical_offsets_status': 'nominal_D435i_RGB_offsets_not_hand_eye_calibrated',
        'step_feature_ids': {'robot_mount_face':92, 'gripper_mount_face':96,
                             'camera_mount_face':121, 'camera_holes':[1900,1901]},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--gmsh-python-path')
    args = parser.parse_args()
    if args.gmsh_python_path:
        sys.path.insert(0, args.gmsh_python_path)
    import gmsh
    import trimesh

    source, out = Path(args.source).resolve(), Path(args.out).resolve()
    if out.exists():
        raise FileExistsError(out)
    datums = extract_datums(source)
    out.mkdir(parents=True)
    (out/'reference').mkdir()
    (out/'meshes').mkdir()
    shutil.copyfile(source, out/'reference'/'realsense_d435i_centered714.step')
    raw = out/'reference'/'tessellation_mm.stl'
    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber('General.Terminal', 0)
        gmsh.model.occ.importShapes(str(source))
        gmsh.model.occ.synchronize()
        # Confirm the nominal camera lies OUTSIDE the solid at its mating
        # surface. This also guards against using STEP axis orientation as
        # though it were the solid's outward-facing normal.
        origin = np.asarray(datums['mount_frame_origin_step_mm'])
        rotation = np.asarray(datums['step_to_mount_rotation'])
        rear = np.asarray(datums['camera_rear_mount_center_m'])
        forward = np.asarray(datums['camera_forward_mount'])
        for offset, expected in ((0.0005, 0), (-0.0005, 1)):
            point_mm = origin + rotation.T @ ((rear+offset*forward)*1000)
            inside = sum(gmsh.model.isInside(dim, tag, point_mm.tolist())
                         for dim, tag in gmsh.model.getEntities(3))
            if inside != expected:
                raise ValueError('Camera mating face points into the STEP solid')
        datums['bracket_volume_m3'] = sum(gmsh.model.occ.getMass(dim, tag)
            for dim, tag in gmsh.model.getEntities(3))*1e-9
        gmsh.option.setNumber('Mesh.MeshSizeMin', 0.7)
        gmsh.option.setNumber('Mesh.MeshSizeMax', 3)
        gmsh.option.setNumber('Mesh.MeshSizeFromCurvature', 24)
        gmsh.model.mesh.generate(2)
        gmsh.write(str(raw))
    finally:
        gmsh.finalize()
    mesh = trimesh.load_mesh(raw)
    origin = np.array(datums['mount_frame_origin_step_mm'])
    rotation = np.array(datums['step_to_mount_rotation'])
    mesh.vertices = (np.asarray(mesh.vertices)-origin) @ rotation.T * 0.001
    mesh.export(out/'meshes'/'realsense_mount.stl')
    raw.unlink()
    datums['mount_mesh_bounds_m'] = mesh.bounds.tolist()
    (out/'mount_datums.json').write_text(json.dumps(datums, indent=2)+'\n')
    print(json.dumps(datums, indent=2))


if __name__ == '__main__':
    main()
