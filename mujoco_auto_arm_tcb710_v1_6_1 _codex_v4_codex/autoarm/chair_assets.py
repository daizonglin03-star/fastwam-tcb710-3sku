"""Two static Laila dining chairs placed on the far side of the worktable."""
from pathlib import Path
import xml.etree.ElementTree as ET

CHAIR_ROOT = Path(__file__).resolve().parents[1] / 'assets' / 'chairs'
# Chair feet sit on the ground plane z=0, outside the table footprint.
CHAIR_POSITIONS = ((-0.36, 0.96, 0.0), (0.56, 0.96, 0.0))


def chair_files():
    return [CHAIR_ROOT / name for name in (
        'laila-dining-chair.zip', 'laila_chair_mujoco.obj', 'chair_atlas.png')]


def add_chairs(world, assets):
    ET.SubElement(assets, 'texture', {
        'name': 'laila_chair_texture', 'type': '2d',
        'file': str(CHAIR_ROOT / 'chair_atlas.png'),
    })
    ET.SubElement(assets, 'material', {
        'name': 'laila_chair_material', 'texture': 'laila_chair_texture',
        'texrepeat': '1 1', 'texuniform': 'false',
        'specular': '0.22', 'shininess': '0.28',
    })
    ET.SubElement(assets, 'mesh', {
        'name': 'laila_chair_mesh',
        'file': str(CHAIR_ROOT / 'laila_chair_mujoco.obj'),
    })
    for index, (x, y, z) in enumerate(CHAIR_POSITIONS, 1):
        body = ET.SubElement(world, 'body', {
            'name': 'LailaChair%d' % index,
            'pos': '%.12g %.12g %.12g' % (x, y, z),
        })
        ET.SubElement(body, 'geom', {
            'name': 'laila_chair%d_visual' % index, 'type': 'mesh',
            'mesh': 'laila_chair_mesh', 'material': 'laila_chair_material',
            'contype': '0', 'conaffinity': '0', 'group': '1', 'mass': '0',
        })
        # Low-poly contact proxies keep the chairs stable and cheap to solve.
        collision = [
            ('seat', '0 0 0.445', '0.20 0.20 0.045'),
            ('back', '0 0.205 0.625', '0.20 0.035 0.25'),
            ('leg_fl', '-0.16 -0.14 0.21', '0.025 0.025 0.21'),
            ('leg_fr', '0.16 -0.14 0.21', '0.025 0.025 0.21'),
            ('leg_bl', '-0.16 0.14 0.21', '0.025 0.025 0.21'),
            ('leg_br', '0.16 0.14 0.21', '0.025 0.025 0.21'),
        ]
        for part, pos, size in collision:
            ET.SubElement(body, 'geom', {
                'name': 'laila_chair%d_%s' % (index, part), 'type': 'box',
                'pos': pos, 'size': size, 'mass': '0',
                'friction': '1.0 0.03 0.002', 'contype': '1',
                'conaffinity': '3', 'group': '3', 'rgba': '0.30 0.18 0.10 0',
            })
