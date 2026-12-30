# 三商品场景

`1028.zip` 中的三个商品已导入 `assets/products/`。默认配置和
`configs/tcb710_realsense_fast.json` 均使用 `simulation.object_scene: "products"`。
重新启动仿真即可看到三个商品，当前默认场景不生成原红色柱体。

| 资产 | 宽 X × 深 Y × 高 Z | 质量 | 初始中心 XY |
| --- | --- | --- | --- |
| `wtnmc_box` | 6 × 4 × 11 cm | 80 g | (0.17, -0.27) m |
| `wznnhz_box` | 5 × 3 × 9 cm | 80 g | (0.32, -0.27) m |
| `ylcnn_box` | 6 × 4 × 11 cm | 80 g | (0.47, -0.27) m |

尺寸读取自原始 `asset_meta.json`，质量沿用随资产提供的 `config.yaml`。
各商品直立放在桌面（Z = 0.74 m），支持重力、桌面接触、商品间碰撞和夹爪接触。
位置定义在 `autoarm/product_assets.py` 的 `PRODUCTS` 中。

原始 OBJ / MTL 和六面 JPG 均保留。MuJoCo 不直接应用 OBJ 的多个 MTL
材质，因此额外生成单张纹理图集 `textures/atlas.png` 和对应
`*_mujoco.obj`，保留原 OBJ 的面朝向和 UV 旋转。需要重新烘焙时运行：

```bash
python scripts/prepare_product_assets.py
```

重新烘焙需要 Pillow；正常运行使用预生成文件。资产中的 Isaac Sim 导入路径
仅为原始资产信息，运行本项目不需要 Isaac Sim。

真实场景检查和启动：

```bash
MUJOCO_GL=egl python main.py doctor --config configs/tcb710_realsense_fast.json --headless --probe
python main.py live --config configs/tcb710_realsense_fast.json --gui --output outputs/products_live.hdf5
```

GUI 需要桌面 OpenGL 环境；输出文件名须尚未使用。
场景截图位于 `outputs/product_scene_preview/agentview.png`。

现有单物体抓取流程默认操作第一个商品 `wtnmc_box`；另外两个商品是可独立运动
的场景物体。本次修改不增加三商品依次抓取的任务调度。
为兼容原控制和数据接口，第一个商品的 MuJoCo body / joint / collision geom
仍分别命名为 `Can` / `can_free_joint` / `can_geom`，其实际几何为盒体。
HDF5 的 `object/can_pose` 和 `object/can_velocity` 仍记录第一个商品，
字段属性 `asset_name` 标明实际资产名；自动任务描述同步使用商品名。
三件商品的完整物理状态均包含在 `state/simulation/qpos` 和 `qvel` 中。

旧 Episode 缺少 `object_scene` 字段时，回放自动选择历史 `"can"` 场景，
保留原柱体、状态维度和模型签名；新 Episode 保存 `"products"` 场景信息，
回放时重建三个商品。商品网格、贴图也纳入可移植模型签名。
