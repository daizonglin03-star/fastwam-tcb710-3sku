# Laila dining chairs

The supplied `laila-dining-chair.zip` is kept in `assets/chairs/` together
with its original nested OBJ/MTL source and TGA textures. The generated
`laila_chair_mujoco.obj` uses the source dimensions (about 0.443 m wide,
0.529 m deep, and 0.796 m high) and maps the source centimeter coordinates to
MuJoCo's Z-up axes. `chair_atlas.png` combines the wood and upholstery maps so
the mesh renders as one MuJoCo material.

Two static chairs are placed on the ground (z = 0) on the side opposite the
TCB710 base at:

```text
(-0.36, 0.96, 0.0) m and (0.56, 0.96, 0.0) m
```

They are mirrored about the table center x = 0.10 m and face the table. Their
visual mesh is accompanied by low-poly seat, back, and leg collision proxies.
The positions are defined in `autoarm/chair_assets.py`.

To regenerate the converted mesh after changing the source files:

```bash
python scripts/prepare_chair_asset.py
```
