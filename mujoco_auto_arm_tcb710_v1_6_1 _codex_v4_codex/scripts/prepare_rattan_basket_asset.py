#!/usr/bin/env python3
"""Convert the uploaded FBX basket to a self-contained MuJoCo OBJ."""
from pathlib import Path
import numpy as np
import assimp_py

ROOT = Path(__file__).resolve().parents[1] / 'assets' / 'rattan_basket'


def main():
    scene = assimp_py.import_file(
        str(ROOT / 'keranjang-buah.fbx'),
        assimp_py.Process_Triangulate | assimp_py.Process_GenNormals |
        assimp_py.Process_JoinIdenticalVertices,
    )
    # Mesh 1 is the FBX's large auxiliary AO/ground plane. Mesh 0 is the
    # actual rattan basket and is the only geometry imported into MuJoCo.
    mesh = scene.meshes[0]
    vertices = np.asarray(mesh.vertices, dtype=np.float32).reshape(-1, 3)
    normals = np.asarray(mesh.normals, dtype=np.float32).reshape(-1, 3)
    uv = np.asarray(mesh.texcoords[0], dtype=np.float32).reshape(-1, 2)
    faces = np.asarray(mesh.indices, dtype=np.uint32).reshape(-1, 3)
    lines = ['# Converted from rattan-fruit-basket.zip / keranjang-buah.fbx',
             '# Source units are meters; auxiliary FBX ground plane omitted.',
             'o rattan_fruit_basket']
    lines.extend('v %.9g %.9g %.9g' % tuple(v) for v in vertices)
    lines.extend('vt %.9g %.9g' % (float(u), 1.0 - float(v)) for u, v in uv)
    lines.extend('vn %.9g %.9g %.9g' % tuple(n) for n in normals)
    lines.extend('f %d/%d/%d %d/%d/%d %d/%d/%d' % (
        int(a)+1, int(a)+1, int(a)+1,
        int(b)+1, int(b)+1, int(b)+1,
        int(c)+1, int(c)+1, int(c)+1) for a, b, c in faces)
    (ROOT / 'rattan_basket_mujoco.obj').write_text('\n'.join(lines) + '\n')
    print('Wrote', ROOT / 'rattan_basket_mujoco.obj',
          'vertices', len(vertices), 'triangles', len(faces))


if __name__ == '__main__':
    main()
