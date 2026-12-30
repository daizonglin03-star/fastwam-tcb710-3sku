"""The three supplied retail boxes, in meters with original six-face artwork."""
from dataclasses import dataclass
from pathlib import Path
import json
import xml.etree.ElementTree as ET

PRODUCT_ROOT = Path(__file__).resolve().parents[1] / 'assets' / 'products'
OBJECT_SCENES = ('products', 'can')
TABLE_HEIGHT = 0.74


@dataclass(frozen=True)
class Product:
    key: str
    xy: tuple
    mass: float = 0.08  # All three supplied config.yaml files specify 80 g.

    @property
    def directory(self):
        return PRODUCT_ROOT / (self.key + '_asset')

    @property
    def half_size(self):
        meta = json.loads((self.directory / 'asset_meta.json').read_text())
        size = meta['size_xyz_m']
        return tuple(size[axis] / 2 for axis in ('width_x', 'depth_y', 'height_z'))


# Equilateral 130 mm triangle entirely inside source_bin_site (220 x 280 mm).
# All SKU assignments allow independent +/-10 mm XY jitter while retaining
# at least 5 mm marker-edge margin and 10 mm conservative open-gripper gap.
# Versioned collection/inference plans permute identities across these slots;
# an instruction must identify appearance, never a fixed source position.
PRODUCTS = (Product('wtnmc_box', (0.105, -0.213708)),
            Product('wznnhz_box', (0.235, -0.213708)),
            Product('ylcnn_box', (0.17, -0.326292)))


def add_products(world, assets):
    for index, product in enumerate(PRODUCTS):
        name = product.key
        ET.SubElement(assets, 'texture', {
            'name': name + '_texture', 'type': '2d',
            'file': str(product.directory / 'textures' / 'atlas.png'),
        })
        ET.SubElement(assets, 'material', {
            'name': name + '_material', 'texture': name + '_texture',
            'texrepeat': '1 1', 'texuniform': 'false',
            'specular': '0.15', 'shininess': '0.1',
        })
        ET.SubElement(assets, 'mesh', {
            'name': name + '_mesh',
            'file': str(product.directory / (name + '_mujoco.obj')),
        })
        half = product.half_size
        position = (*product.xy, TABLE_HEIGHT + half[2] + 0.0005)
        # Preserve the single-object control/recording API for the first box.
        # "Can" is a compatibility name, and contains no cylinder geometry.
        body = ET.SubElement(world, 'body', {
            'name': 'Can' if index == 0 else name,
            'pos': ' '.join('%.12g' % value for value in position),
        })
        ET.SubElement(body, 'freejoint', {
            'name': 'can_free_joint' if index == 0 else name + '_free_joint',
        })
        ET.SubElement(body, 'geom', {
            'name': 'can_geom' if index == 0 else name + '_collision',
            'type': 'box', 'size': ' '.join('%.12g' % value for value in half),
            'mass': str(product.mass), 'friction': '2.5 0.04 0.003',
            'contype': '1', 'conaffinity': '7', 'group': '3', 'rgba': '0 0 0 0',
        })
        ET.SubElement(body, 'geom', {
            'name': name + '_visual', 'type': 'mesh', 'mesh': name + '_mesh',
            'material': name + '_material', 'mass': '0',
            'contype': '0', 'conaffinity': '0', 'group': '1',
        })


def product_files():
    """Files affecting model geometry/appearance, for portable replay hashes."""
    return [path for product in PRODUCTS for path in (
        product.directory / 'asset_meta.json',
        product.directory / (product.key + '_mujoco.obj'),
        product.directory / 'textures' / 'atlas.png',
    )]
