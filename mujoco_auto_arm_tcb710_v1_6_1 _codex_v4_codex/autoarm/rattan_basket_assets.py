"""The uploaded rattan fruit basket, converted from its FBX source."""
from pathlib import Path
import xml.etree.ElementTree as ET

RATTAN_ROOT = Path(__file__).resolve().parents[1] / 'assets' / 'rattan_basket'
# Source FBX is Z-up and has a shallow 0.40 x 0.33 x 0.075 m basket.
RATTAN_POS = (0.17, 0.27, 0.775)


def rattan_files():
    return [RATTAN_ROOT / name for name in (
        'rattan-fruit-basket.zip', 'keranjang-buah.fbx',
        'rattan_basket_mujoco.obj')]


def add_rattan_basket(world, assets):
    ET.SubElement(assets, 'material', {
        'name': 'rattan_basket_material', 'rgba': '0.58 0.32 0.12 1',
        'specular': '0.12', 'shininess': '0.18',
    })
    ET.SubElement(assets, 'mesh', {
        'name': 'rattan_basket_mesh',
        'file': str(RATTAN_ROOT / 'rattan_basket_mujoco.obj'),
    })
    body = ET.SubElement(world, 'body', {
        'name': 'Basket', 'pos': ' '.join('%.12g' % v for v in RATTAN_POS),
    })
    # The basket is a scene prop fixed to the tabletop. Keeping it static
    # prevents gravity/inertia from rotating the shallow fruit basket during
    # the existing pick-and-place trajectory.
    ET.SubElement(body, 'geom', {
        'name': 'rattan_basket_visual', 'type': 'mesh',
        'mesh': 'rattan_basket_mesh', 'material': 'rattan_basket_material',
        'contype': '0', 'conaffinity': '0', 'group': '1', 'mass': '0',
    })
    # The FBX contains an auxiliary ground/AO plane; it is deliberately
    # omitted. This compact support proxy gives the basket table contact.
    ET.SubElement(body, 'geom', {
        'name': 'rattan_basket_support', 'type': 'box',
        'pos': '0 0 -0.035', 'size': '0.17 0.14 0.001', 'mass': '0.18',
        'friction': '1.5 0.04 0.003', 'contype': '1', 'conaffinity': '7',
        'group': '3', 'rgba': '0.35 0.18 0.06 0',
    })
