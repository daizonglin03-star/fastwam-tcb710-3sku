#!/usr/bin/env python3
"""Convert the supplied home assets. Requires bpy only during conversion.

Unpack the four supplied archives into assets/home_dining/source/{oak,picture,
plant,sideboard}. The sideboard's nested source ZIP must be unpacked to
sideboard/model. Run with a Blender Python runtime that also has Pillow and
trimesh; the simulation itself does not require Blender.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageOps

ROOT = Path(__file__).resolve().parents[1] / 'assets' / 'home_dining'


def write_obj(path, triangles):
    """Keep split UVs and normals, deduplicating identical OBJ corners."""
    lines, faces, lookup = [], [], {}
    for tri in triangles:
        face = []
        for p, uv, normal in tri:
            key = tuple(round(float(v), 8) for v in (*p, *uv, *normal))
            if key not in lookup:
                lookup[key] = len(lookup) + 1
                lines.extend(('v %.8g %.8g %.8g' % tuple(p),
                              'vt %.8g %.8g' % tuple(uv),
                              'vn %.8g %.8g %.8g' % tuple(normal)))
            face.append(str(lookup[key]))
        faces.append('f ' + ' '.join('%s/%s/%s' % (i, i, i) for i in face))
    path.write_text('# Converted for native MuJoCo; Z up, meters\n' + '\n'.join(lines + faces) + '\n')
    return len(faces)


def wood_and_rug():
    tex = ROOT / 'textures'
    im = Image.open(ROOT / 'source/oak/textures/oak_veneer_03_diff_2k.jpg').convert('RGB')
    im.save(tex / 'oak.png')
    rng = np.random.default_rng(710)
    out = Image.new('RGB', (2048, 2048))
    for j in range(8):
        for k in range(-1, 3):
            x = k*1024 + (j % 2)*512
            patch = im.crop((int(rng.integers(0, 900)), 0, 2048, 2048)).resize((1024, 256))
            patch = ImageEnhance.Color(patch).enhance(.72)
            patch = ImageEnhance.Brightness(patch).enhance(float(rng.uniform(1., 1.12)))
            out.paste(patch, (x, j*256))
            d = ImageDraw.Draw(out)
            d.line((x, j*256, x+1024, j*256), fill=(118, 94, 66), width=2)
            d.line((x, j*256, x, j*256+255), fill=(118, 94, 66), width=2)
    out.save(tex / 'floor.png')
    y, x = np.indices((1024, 1024))
    n = rng.normal(0, 2, (1024, 1024)) + (x % 4 < 2)*2 + (y % 4 < 2)*2
    rug = np.stack([207+n, 194+n, 169+n], axis=2)
    rug[(x < 30) | (x > 993) | (y < 30) | (y > 993)] *= .75
    Image.fromarray(np.uint8(np.clip(rug, 0, 255))).save(tex / 'rug.png')


def wall_print(manifest):
    # Reuse the supplied photograph, cropping the stretched atlas margins.
    src = ROOT / 'source/picture/textures/standing_picture_frame_02_artwork_diff_2k.png'
    im = Image.open(src).convert('RGB')
    w, h = im.size
    im = im.crop((int(w*.16), 0, int(w*.84), h))
    ImageOps.fit(im, (1600, 850), centering=(.5, .35)).save(ROOT / 'textures/wall_art.png')
    points = [np.array([x, y, z]) for y in (-.001, .001)
              for x, z in ((-.88, -.45), (.88, -.45), (.88, .45), (-.88, .45))]
    uv = [np.array(v) for v in ((1, 0), (0, 0), (0, 1), (1, 1))]*2
    triangles = []
    for face in ((4, 6, 5), (4, 7, 6), (0, 1, 2), (0, 2, 3),
                 (0, 4, 5), (0, 5, 1), (1, 5, 6), (1, 6, 2),
                 (2, 6, 7), (2, 7, 3), (3, 7, 4), (3, 4, 0)):
        normal = np.cross(points[face[1]]-points[face[0]], points[face[2]]-points[face[0]])
        normal /= np.linalg.norm(normal)
        triangles.append([(points[i], uv[i], normal) for i in face])
    write_obj(ROOT / 'meshes/wall_art.obj', triangles)
    manifest['materials']['wall_art'] = {'texture': 'textures/wall_art.png'}


def sideboard(manifest):
    import trimesh
    source = ROOT / 'source/sideboard'
    scene = trimesh.load(source / 'model/Mid Century Teak Credenza Sideboard.obj',
                         force='scene', process=False)
    mid = scene.bounds.mean(axis=0)
    parts = []
    for i, (name, mesh) in enumerate(scene.geometry.items()):
        p = np.asarray(mesh.vertices).copy()
        # Source millimeters: Z width, X depth (positive toward the doors), Y up.
        p = np.column_stack((p[:, 2]-mid[2], p[:, 0]-mid[0], p[:, 1]))*.001
        normals = np.asarray(mesh.vertex_normals)[:, [2, 0, 1]]
        uv = np.asarray(mesh.visual.uv)
        key = 'teak_burl' if 'Burl' in name else 'teak'
        filename = 'ROSE1.jpg' if 'Burl' in name else '133_golden_teak_fine_wood_PBR_texture_seam.jpg'
        texture = 'textures/' + key + '.png'
        Image.open(source / 'textures' / filename).convert('RGB').save(ROOT / texture)
        manifest['materials'][key] = {'texture': texture}
        triangles = [[(p[v], uv[v], normals[v]) for v in face] for face in mesh.faces]
        dest = 'meshes/sideboard_%d.obj' % i
        count = write_obj(ROOT / dest, triangles)
        parts.append({'mesh': dest, 'material': key, 'triangles': count})
    manifest['objects']['sideboard'] = {'parts': parts, 'size_m': [1.35, .393644, .637]}


def blend_asset(key, filename, manifest, inspect=False):
    import bpy
    bpy.ops.wm.open_mainfile(filepath=str(ROOT / 'source' / key / filename),
                             load_ui=False, use_scripts=False)
    objects = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    if inspect:
        for o in objects:
            print(key, o.name, 'dimensions', tuple(o.dimensions), 'faces', len(o.data.polygons))
            for m in o.data.materials:
                if m:
                    print(' material', m.name, 'color', tuple(m.diffuse_color))
                    for n in m.node_tree.nodes if m.use_nodes else []:
                        if n.type == 'TEX_IMAGE':
                            print('  image', n.name, n.image.filepath if n.image else None)
        return
    graph = bpy.context.evaluated_depsgraph_get()
    coords = np.array([tuple(o.matrix_world @ v.co) for o in objects for v in o.data.vertices])
    low, high = coords.min(axis=0), coords.max(axis=0)
    center = (low + high)*.5
    scale = 1.2/(high[2]-low[2]) if key == 'plant' else 1.
    transform = np.array([center[0], center[1], low[2]])
    groups = defaultdict(list)
    materials = {}
    for obj in objects:
        if key == 'plant' and 'dirt' in obj.name:
            # The scan's soil has >50k faces; retain its shape with a light mesh.
            mod = obj.modifiers.new('MuJoCo soil simplification', 'DECIMATE')
            mod.ratio = .06
            graph.update()
        evaluated = obj.evaluated_get(graph)
        mesh = evaluated.to_mesh()
        mesh.calc_loop_triangles()
        uv_layer = mesh.uv_layers.active
        matrix = np.array(obj.matrix_world)
        nmat = np.linalg.inv(matrix[:3, :3]).T
        for material in mesh.materials:
            if material is None or material.name in materials:
                continue
            if key == 'picture' and 'glass' in material.name:
                continue
            images = [n.image for n in material.node_tree.nodes
                      if n.type == 'TEX_IMAGE' and n.image] if material.use_nodes else []
            diffuse = next((i for i in images if '_diff_' in i.filepath), None)
            # Frame artwork and frame use distinct base-color images.
            matkey = key + '_' + str(len(materials))
            desc = {}
            if diffuse:
                src = ROOT / 'source' / key / 'textures' / Path(diffuse.filepath).name
                dest = 'textures/' + matkey + '.png'
                Image.open(src).convert('RGB').save(ROOT / dest)
                desc['texture'] = dest
            else:
                desc['rgba'] = ' '.join('%.5g' % c for c in material.diffuse_color)
            alpha = next((i for i in images if '_alpha_' in i.filepath), None)
            mask = None
            if alpha:
                src = ROOT / 'source' / key / 'textures' / Path(alpha.filepath).name
                mask = np.array(Image.open(src).convert('L'))
            materials[material.name] = (matkey, mask)
            manifest['materials'][matkey] = desc
        positions = np.array([tuple(obj.matrix_world @ v.co) for v in mesh.vertices])
        positions = (positions-transform)*scale
        for tri in mesh.loop_triangles:
            mat = mesh.materials[tri.material_index]
            if key == 'picture' and 'glass' in mat.name:
                # Omit the cover pane; its PBR transmission is unsupported here.
                continue
            matkey, alpha = materials[mat.name]
            corners = []
            for vertex, loop in zip(tri.vertices, tri.loops):
                uv = np.array(uv_layer.data[loop].uv) if uv_layer else np.zeros(2)
                normal = nmat @ np.array(mesh.corner_normals[loop].vector)
                normal /= max(np.linalg.norm(normal), 1e-10)
                corners.append((positions[vertex], uv, normal))
            if alpha is None:
                groups[matkey].append(corners)
            else:
                clip_leaf(corners, alpha, groups[matkey])
        evaluated.to_mesh_clear()
    parts = []
    for i, (material, triangles) in enumerate(groups.items()):
        if not triangles:
            continue
        dest = 'meshes/%s_%d.obj' % (key, i)
        parts.append({'mesh': dest, 'material': material,
                      'triangles': write_obj(ROOT / dest, triangles)})
    manifest['objects'][key] = {'parts': parts, 'size_m': ((high-low)*scale).tolist()}
    print(key, manifest['objects'][key], flush=True)


def clip_leaf(tri, mask, output, depth=0):
    """Tessellate opacity masks into geometry; MuJoCo cannot alpha-test leaves."""
    uvs = np.array([v[1] for v in tri])
    if depth < 5 and np.ptp(uvs, axis=0).max() > .022:
        mid = [tuple((np.asarray(tri[i][k])+np.asarray(tri[(i+1)%3][k]))*.5
                     for k in range(3)) for i in range(3)]
        for t in ((tri[0],mid[0],mid[2]), (mid[0],tri[1],mid[1]),
                  (mid[2],mid[1],tri[2]), (mid[0],mid[1],mid[2])):
            clip_leaf(t, mask, output, depth+1)
        return
    uv = uvs.mean(axis=0)
    x = int((uv[0] % 1)*(mask.shape[1]-1))
    y = int((1-uv[1] % 1)*(mask.shape[0]-1))
    if mask[y, x] >= 128:
        output.append(tri)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inspect', action='store_true')
    args = parser.parse_args()
    for name in ('meshes', 'textures'):
        (ROOT / name).mkdir(exist_ok=True)
    manifest = {'materials': {}, 'objects': {}}
    if not args.inspect:
        for pattern in ('picture_*.obj', 'plant_*.obj', 'sideboard_*.obj', 'wall_art.obj'):
            for generated in (ROOT / 'meshes').glob(pattern):
                generated.unlink()
        for pattern in ('picture_*.png', 'plant_*.png'):
            for generated in (ROOT / 'textures').glob(pattern):
                generated.unlink()
        wood_and_rug()
        wall_print(manifest)
        sideboard(manifest)
    blend_asset('picture', 'standing_picture_frame_02_2k.blend', manifest, args.inspect)
    blend_asset('plant', 'potted_plant_02_2k.blend', manifest, args.inspect)
    if not args.inspect:
        manifest['files'] = sorted(str(p.relative_to(ROOT)) for folder in ('meshes','textures')
                                   for p in (ROOT/folder).iterdir() if p.is_file() and p.suffix in ('.png', '.obj'))
        (ROOT / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')


if __name__ == '__main__':
    main()
