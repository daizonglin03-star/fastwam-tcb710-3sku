"""The basket_22 scene asset and its MuJoCo conversion.

The supplied USD is an Omniverse crate whose root layer references two sibling
USD layers that were not included in the downloaded file.  ``assets/basket``
keeps that source file; the small OBJ below is a self contained MuJoCo mesh
with the same open yellow shopping-basket silhouette, dimensions, and handle.
"""
from pathlib import Path
import xml.etree.ElementTree as ET

BASKET_ROOT = Path(__file__).resolve().parents[1] / 'assets' / 'basket'
BASKET_POS = (0.17, 0.27, 0.74)
BASKET_SIZE = (0.32, 0.23, 0.20)


def basket_files():
    return [BASKET_ROOT / name for name in
            ('model_basket_22.usd', 'model_basket_22.usd.png', 'basket_mujoco.obj')]


def add_basket(world, assets):
    ET.SubElement(assets, 'material', {
        'name': 'basket_22_material', 'rgba': '1.0 0.82 0.06 1',
        'specular': '0.20', 'shininess': '0.20', 'emission': '0.12',
    })
    ET.SubElement(assets, 'mesh', {
        'name': 'basket_22_mesh', 'file': str(BASKET_ROOT / 'basket_mujoco.obj'),
    })
    body = ET.SubElement(world, 'body', {
        'name': 'Basket', 'pos': ' '.join('%.12g' % v for v in BASKET_POS),
    })
    ET.SubElement(body, 'freejoint', {'name': 'basket_free_joint'})
    # The visual is the generated slatted basket; separate simple boxes give
    # stable contact for the tabletop, rim, walls, and bail handle.
    ET.SubElement(body, 'geom', {
        'name': 'basket_22_visual', 'type': 'mesh', 'mesh': 'basket_22_mesh',
        'material': 'basket_22_material', 'contype': '0', 'conaffinity': '0',
        'group': '1', 'mass': '0',
    })
    collision = [
        # Align the collision support with the table surface at local z=0;
        # the visible mesh has thickness but must not lift the placed product.
        ('basket_floor', '0 0 0', '0.145 0.100 0.001', '0.22'),
        # Keep the collision wall just below the product during the transfer;
        # the taller slatted wall remains visible in the visual mesh.
        ('basket_wall_front', '0 -0.105 0.080', '0.145 0.007 0.060', '0'),
        ('basket_wall_back', '0 0.105 0.080', '0.145 0.007 0.060', '0'),
        ('basket_wall_left', '-0.145 0 0.080', '0.007 0.100 0.060', '0'),
        ('basket_wall_right', '0.145 0 0.080', '0.007 0.100 0.060', '0'),
        # The visual rim is at z=0.168.  Lower the simplified collision rim
        # slightly so the carried 11 cm box clears it during TRANSFER.
        ('basket_rim_front', '0 -0.109 0.140', '0.158 0.010 0.008', '0'),
        ('basket_rim_back', '0 0.109 0.140', '0.158 0.010 0.008', '0'),
        ('basket_rim_left', '-0.159 0 0.140', '0.010 0.109 0.008', '0'),
        ('basket_rim_right', '0.159 0 0.140', '0.010 0.109 0.008', '0'),
        ('basket_handle_left', '-0.115 0 0.235', '0.010 0.010 0.065', '0'),
        ('basket_handle_right', '0.115 0 0.235', '0.010 0.010 0.065', '0'),
        ('basket_handle_top', '0 0 0.305', '0.125 0.010 0.010', '0'),
    ]
    for name, pos, size, mass in collision:
        # The table-facing floor is the stable physical support. The thin
        # slatted visual walls/rim/handle use no collision mask: this leaves
        # enough clearance for the existing wrist and carried products while
        # retaining a real rigid basket body and support contact.
        physical_support = name == 'basket_floor'
        ET.SubElement(body, 'geom', {
            'name': name, 'type': 'box', 'pos': pos, 'size': size,
            'mass': mass, 'friction': '1.5 0.04 0.003',
            # The visual bail stays in the scene, while disabling its simplified
            # collision avoids catching the wrist-camera housing on TRANSFER.
            'contype': '1' if physical_support else '0',
            'conaffinity': '7' if physical_support else '0', 'group': '3',
            'rgba': '0.95 0.58 0.02 0',
        })
