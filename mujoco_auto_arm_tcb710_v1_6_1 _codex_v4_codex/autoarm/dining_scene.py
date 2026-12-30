"""Optional visual furnishing; the original task's contact geometry is retained."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


DINING_ROOT = Path(__file__).resolve().parents[1] / 'assets' / 'home_dining'
ENVIRONMENT_PROFILES = ('legacy', 'warm_dining')


def dining_files():
    manifest = DINING_ROOT / 'manifest.json'
    data = json.loads(manifest.read_text())
    return [manifest] + [DINING_ROOT / name for name in data['files']]


def add_warm_dining(muj, world, assets):
    """Add a 6.2 x 5.2 m dining room without introducing contact pairs/DOFs."""
    import mujoco
    # MuJoCo scales near/far clipping by stat.extent. Keep the task's original
    # metric clip planes; otherwise a larger room clips away the wrist fingers.
    unfurnished = mujoco.MjModel.from_xml_string(ET.tostring(muj, encoding='unicode'))
    ET.SubElement(muj, 'statistic', {'extent': '%.17g' % unfurnished.stat.extent})
    manifest = json.loads((DINING_ROOT / 'manifest.json').read_text())
    ET.SubElement(assets, 'texture', {'name': 'home_sky', 'type': 'skybox',
        'builtin': 'gradient', 'rgb1': '0.79 0.84 0.87', 'rgb2': '0.96 0.93 0.86',
        'width': '256', 'height': '1536'})

    def material(name, color, texture=None, repeat='1 1', specular='0.12'):
        attr = {'name': 'home_' + name, 'rgba': color, 'specular': specular,
                'shininess': '0.12', 'reflectance': '0'}
        if texture:
            ET.SubElement(assets, 'texture', {'name': 'home_' + name + '_tex',
                'type': '2d', 'file': str(DINING_ROOT / texture)})
            attr.update(texture='home_' + name + '_tex', texrepeat=repeat,
                        texuniform='false')
        ET.SubElement(assets, 'material', attr)
        return attr['name']

    materials = {
        'plaster': material('plaster', '0.96 0.92 0.83 1'),
        'trim': material('trim', '0.94 0.91 0.84 1'),
        'wood': material('oak', '0.72 0.66 0.56 1', 'textures/oak.png'),
        'floor': material('floor', '0.88 0.84 0.75 1', 'textures/floor.png', '3 3'),
        'rug': material('rug', '1 1 1 1', 'textures/rug.png'),
        'sage': material('sage', '0.46 0.52 0.41 1'),
        'brass': material('brass', '0.44 0.31 0.15 1', specular='0.35'),
        'linen': material('linen', '0.91 0.82 0.65 1'),
        'sky': material('sky', '0.78 0.86 0.89 1'),
    }
    for key, desc in manifest['materials'].items():
        materials[key] = material(key, desc.get('rgba', '1 1 1 1'), desc.get('texture'))

    def geom(name, kind, pos, size=None, mat='wood', **extra):
        attr = {'name': 'home_' + name, 'type': kind, 'pos': pos,
                'contype': '0', 'conaffinity': '0', 'mass': '0', 'group': '1',
                'material': materials[mat]}
        if size:
            attr['size'] = size
        attr.update(extra)
        return ET.SubElement(world, 'geom', attr)

    # Change appearance only on the two original physical support surfaces.
    for name, mat in [('table', 'wood'), ('ground', 'floor')]:
        surface = world.find("geom[@name='%s']" % name)
        surface.set('material', materials[mat])
        surface.attrib.pop('rgba', None)
    # Plane size affects its visible extent; its contact surface remains infinite.
    world.find("geom[@name='ground']").set('size', '3.1 2.6 0.1')
    geom('back_wall', 'box', '0 -2.65 1.5', '3.15 0.05 1.5', 'plaster')
    geom('left_wall', 'box', '-3.05 0 1.5', '0.05 2.65 1.5', 'plaster')
    geom('back_skirting', 'box', '0 -2.585 0.065', '3.0 0.015 0.065', 'trim')
    geom('left_skirting', 'box', '-2.985 0 0.065', '0.015 2.6 0.065', 'trim')
    geom('wall_band', 'box', '0 -2.585 0.82', '3.0 0.012 0.016', 'wood')
    geom('rug', 'box', '0.10 0.22 0.003', '1.1 1.35 0.002', 'rug')
    for i, (x, y) in enumerate(((-.49, -.54), (.69, -.54), (-.49, .54), (.69, .54))):
        geom('table_leg%d' % i, 'box', '%g %g 0.33' % (x, y), '0.035 0.035 0.33')
    geom('table_apron_front', 'box', '0.10 0.54 0.63', '0.61 0.025 0.035')
    geom('table_apron_back', 'box', '0.10 -0.54 0.63', '0.61 0.025 0.035')

    # Imported furniture is appended to worldbody: no additional rigid-body state.
    placements = {
        'sideboard': ('-0.35 -2.29 0', '1 0 0 0'),
        'picture': ('-0.55 -2.20 0.637', '0 0 0 1'),
        'plant': ('-2.13 -1.96 0', '1 0 0 0'),
    }
    for obj, (pos, quat) in placements.items():
        for i, part in enumerate(manifest['objects'][obj]['parts']):
            mesh = 'home_%s_mesh%d' % (obj, i)
            ET.SubElement(assets, 'mesh', {'name': mesh, 'file': str(DINING_ROOT / part['mesh'])})
            geom('%s_%d' % (obj, i), 'mesh', pos, mat=part['material'], mesh=mesh, quat=quat)

    # Window on the left wall with a recessed pale-blue pane and simple curtains.
    geom('window_glass', 'box', '-2.985 0.25 1.88', '0.009 0.73 0.65', 'sky')
    for i, y in enumerate((-.51, 1.01)):
        geom('window_jamb%d' % i, 'box', '-2.955 %g 1.88' % y, '0.035 0.035 0.70', 'trim')
    for i, z in enumerate((1.20, 2.56)):
        geom('window_rail%d' % i, 'box', '-2.955 0.25 %g' % z, '0.035 0.79 0.035', 'trim')
    geom('window_mullion', 'box', '-2.94 0.25 1.88', '0.035 0.018 0.65', 'trim')
    geom('window_sill', 'box', '-2.91 0.25 1.18', '0.12 0.84 0.03', 'wood')
    for i, center in enumerate((-.70, 1.20)):
        for j in range(7):
            geom('curtain%d_%d' % (i, j), 'capsule', '-2.86 %g 1.72' % (center + (j-3)*.055),
                 '0.047 0.84', 'linen')

    # A restrained sage panel and wall moulding provide scale behind the cabinet.
    geom('sage_panel', 'box', '-0.35 -2.583 1.65', '1.00 0.012 0.56', 'sage')
    ET.SubElement(assets, 'mesh', {'name': 'home_wall_art_mesh',
                                  'file': str(DINING_ROOT / 'meshes/wall_art.obj')})
    geom('wall_art', 'mesh', '-0.35 -2.559 1.65', mat='wall_art', mesh='home_wall_art_mesh')
    for i, x in enumerate((-1.39, .69)):
        geom('panel_stile%d' % i, 'box', '%g -2.563 1.65' % x, '0.012 0.012 0.60', 'wood')
    for i, z in enumerate((1.05, 2.25)):
        geom('panel_rail%d' % i, 'box', '-0.35 -2.563 %g' % z, '1.052 0.012 0.012', 'wood')

    # Decorative floor lamp stays well outside the robot's reach.
    geom('lamp_base', 'cylinder', '1.70 -2.13 0.025', '0.17 0.025', 'brass')
    geom('lamp_stem', 'cylinder', '1.70 -2.13 0.76', '0.012 0.72', 'brass')
    geom('lamp_shade', 'cylinder', '1.70 -2.13 1.50', '0.23 0.17', 'linen')
    geom('lamp_cap', 'sphere', '1.70 -2.13 1.69', '0.027', 'brass')

    visual = muj.find('visual')
    ET.SubElement(visual, 'global', {'offwidth': '1440', 'offheight': '1080',
                                   'azimuth': '235', 'elevation': '-24'})
    ET.SubElement(visual, 'quality', {'shadowsize': '4096', 'offsamples': '4'})
    ET.SubElement(visual, 'headlight', {'ambient': '0.15 0.15 0.15',
                                     'diffuse': '0.18 0.18 0.17', 'specular': '0.03 0.03 0.03'})
    for light in list(world.findall('light')):
        world.remove(light)
    for attr in (
        {'pos': '-2 0.2 2.6', 'dir': '0.6 -0.15 -1', 'diffuse': '0.32 0.32 0.30',
         'ambient': '0.22 0.21 0.20', 'castshadow': 'false', 'directional': 'true'},
        {'pos': '1.8 1.3 2.7', 'dir': '-0.3 -0.2 -1', 'diffuse': '0.16 0.16 0.16',
         'ambient': '0.12 0.12 0.12', 'castshadow': 'false', 'directional': 'true'},
        {'pos': '0 0 2.8', 'dir': '0 0 -1', 'diffuse': '0.19 0.18 0.16',
         'ambient': '0.03 0.03 0.03', 'castshadow': 'true', 'directional': 'true'},
        {'pos': '1.70 -2.13 1.45', 'dir': '0 0 -1', 'diffuse': '0.22 0.15 0.08',
         'castshadow': 'false', 'attenuation': '1 0.5 0.5', 'cutoff': '85'},
    ):
        ET.SubElement(world, 'light', attr)
    # Keep the collection cameras unchanged; these two are for room inspection.
    for name, pos, target, fov in (
        ('room_overview', [3.9, 5., 3.1], [-.15, -.45, 1.05], 52),
        ('room_detail', [2.6, 2.8, 2.0], [-.25, -.65, .95], 58),
    ):
        forward = np.asarray(target)-np.asarray(pos)
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0., 0., 1.])
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        ET.SubElement(world, 'camera', {'name': name, 'pos': ' '.join(map(str, pos)),
            'xyaxes': ' '.join('%.12g' % v for v in np.concatenate((right, up))), 'fovy': str(fov)})
