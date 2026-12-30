#!/usr/bin/env python3
"""Convert the nested Laila dining-chair OBJ into one MuJoCo mesh/material."""
from pathlib import Path
import io
import zipfile

import numpy as np
from PIL import Image
import trimesh

ROOT = Path(__file__).resolve().parents[1] / 'assets' / 'chairs'
SOURCE = ROOT / 'source'


def main():
    obj = SOURCE / 'Laila Dining Chair.obj'
    scene = trimesh.load(obj, force='scene', process=False)
    # Material__4 is the wood map, Fabric_A01... is the light upholstery map,
    # and Material__5 is the dark metal/plastic frame.
    atlas = Image.new('RGB', (1024, 512), (18, 18, 18))
    atlas.paste(Image.open(SOURCE / 'Map__4_Color_Correction.tga').convert('RGB'), (0, 0))
    atlas.paste(Image.open(SOURCE / 'Map__5_Color_Correction.tga').convert('RGB'), (512, 0))
    atlas.save(ROOT / 'chair_atlas.png')

    lines = ['# MuJoCo Laila chair conversion, source units cm -> meters', 'o laila_dining_chair']
    vertex_offset = 0
    material_names = ('Material__4', 'Material__5', 'Fabric_A01_20cm__1')
    for name, mesh in scene.geometry.items():
        vertices = np.asarray(mesh.vertices, dtype=float)
        # Source axes: X width, Y up, Z depth. MuJoCo: X width, Y depth,
        # Z up. Negating source Z makes the chair back face +Y, toward the
        # table when chairs are placed on its +Y side.
        transformed = np.column_stack((vertices[:, 0], -vertices[:, 2], vertices[:, 1])) * 0.01
        lines.extend('v %.9g %.9g %.9g' % tuple(v) for v in transformed)
        uv = np.asarray(mesh.visual.uv, dtype=float)
        tile = 1 if name == 'Material__5' else (0 if name == 'Material__4' else 1)
        # Put frame on the dark tile and upholstery on the light tile.  The
        # wood tile is retained for the chair's wooden rails and legs.
        if name == 'Fabric_A01_20cm__1':
            tile = 1
        elif name == 'Material__4':
            tile = 0
        for u, v in uv:
            lines.append('vt %.9g %.9g' % ((u + tile) * 0.5, 1.0 - v))
        for face in np.asarray(mesh.faces, dtype=int):
            refs = ['%d/%d' % (vertex_offset + int(i) + 1,
                               vertex_offset + int(i) + 1) for i in face]
            lines.append('f ' + ' '.join(refs))
        vertex_offset += len(vertices)
    (ROOT / 'laila_chair_mujoco.obj').write_text('\n'.join(lines) + '\n')
    print('Wrote', ROOT / 'laila_chair_mujoco.obj', 'vertices', vertex_offset)


if __name__ == '__main__':
    main()
