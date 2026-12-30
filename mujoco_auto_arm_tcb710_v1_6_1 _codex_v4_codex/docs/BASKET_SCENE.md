# Basket scene

The current products scene uses the uploaded `rattan-fruit-basket.zip`, kept in
`assets/rattan_basket/`. Its `keranjang-buah.fbx` source is converted to the
self-contained `rattan_basket_mujoco.obj`; the FBX auxiliary ground/AO plane
is omitted, while the rattan basket mesh and its brown material are retained.

The previous yellow `basket_22` asset is no longer referenced by the scene.

The basket is a static rigid body named `Basket`, placed at the former green
target marker center `(0.17, 0.27, 0.74)` m. The green target marker is removed
from the products scene. The blue source marker remains so the existing
pick-and-place task still has a visible pickup area. The three supplied product
boxes remain in that source area; the current task continues to pick the first
box and place it at the basket center.

To regenerate the self-contained mesh after changing the source conversion,
run:

```bash
python scripts/prepare_rattan_basket_asset.py
```

重新转换需要安装 `assimp_py`；正常运行仿真不需要 FBX 转换依赖。
