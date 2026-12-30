# 温馨餐厅布景

`configs/default.json` 和 `configs/tcb710_realsense_fast.json` 已启用
`simulation.environment_profile: "warm_dining"`。约 6.2 × 5.2 m 的开放式
餐厅采用奶油色墙面、浅橡木地面与餐桌、柚木餐边柜、海岸照片、盆栽、
亚麻色窗帘、地毯和落地灯。原有两把 Laila 餐椅与藤篮继续使用。

## 查看

实际 MuJoCo 渲染：

- [全景](../outputs/warm_dining_preview/room_overview.png)
- [餐厅近景](../outputs/warm_dining_preview/room_detail.png)
- [GUI 初始视角](../outputs/warm_dining_preview/gui_initial.png)
- [原采集外部相机](../outputs/warm_dining_preview/agentview.png)
- [抓取时的腕部相机](../outputs/warm_dining_preview/grasp_robot0_eye_in_hand.png)

已录制的抓取示例包含 244 帧/相机的原生 640×480 RGBD：

```bash
python main.py replay --episode outputs/warm_dining_episode.hdf5 \
  --mode state --gui --playback-rate 1 --hold-at-end
```

实时操作和重新采集：

```bash
python main.py live --config configs/tcb710_realsense_fast.json \
  --gui --output outputs/warm_dining_live_001.hdf5

MUJOCO_GL=egl python main.py run --config configs/tcb710_realsense_fast.json \
  --headless --output outputs/warm_dining_run_001.hdf5
```

每次采集应使用新的输出文件名。MuJoCo GUI 初始视角展示房间，可以用鼠标
旋转和缩放；采集用的 `agentview` 与 `robot0_eye_in_hand` 相机保持原位。
额外提供 `room_overview` 和 `room_detail` 两个房间展示相机。

## 资产与转换

原始文件保留在 `assets/home_dining/source/`，运行只使用该目录外的预生成文件，
无需安装 Blender。四份用户资产分别用于：

| 资产 | 用途 |
| --- | --- |
| `oak_veneer_03_2k.blend.zip` | 桌面、桌腿、木饰条；由同一木纹拼接出错缝地板 |
| `standing_picture_frame_02_2k.blend.zip` | 餐边柜上的立式相框；原照片另裁切为墙面挂画 |
| `potted_plant_02_2k.blend.zip` | 角落盆栽，等比缩放至约 1.2 m 高 |
| `mid-century-teak-sideboard-credenza.zip` | 1.35 × 0.394 × 0.637 m 的柚木餐边柜 |

墙面、窗框、窗帘、桌腿和落地灯使用 MuJoCo 基础几何搭建。地毯纹理由脚本生成。
`.blend` 读取关闭了自动脚本执行。

MuJoCo 固定管线使用基础颜色贴图与简单材质，没有复现 Blender 的全套 PBR
节点。叶片 alpha 轮廓转换成实际三角面，避免矩形底板；高面数土壤简化至
原面的约 6%，相框透明玻璃盖片省略，保留相框与照片。

重新转换使用 `scripts/prepare_dining_assets.py`，需要 Blender 的 `bpy`、
Pillow、NumPy 和 trimesh。临时转换运行时安装在 `/tmp/autoarm-bpy-official`，
没有修改项目的 Python 依赖：

```bash
PYTHONPATH=/tmp/autoarm-bpy-official python scripts/prepare_dining_assets.py
```

该临时运行时被系统清理后，需要另行安装 Blender Python 运行时再转换；
正常运行仿真不依赖它。布景布局位于 `autoarm/dining_scene.py`，
运行资产列表和尺寸位于 `assets/home_dining/manifest.json`。

## 抓取隔离与回放

新增几何直接挂在世界坐标系下，均设置 `mass=0`、`contype=0`、`conaffinity=0`，
不增加自由度或刚体状态。家具、墙面和窗帘位于原桌面工作区外。原机械臂、
三个商品、藤篮、餐椅的物理参数和桌面接触保持原样；地面无限平面的
尺寸只扩大可见范围。新增布景是视觉布景，不作为可交互、带碰撞的家具。

扩大房间会改变 MuJoCo 自动计算的 `stat.extent`，进而改变实际近远裁剪距离。
这里使用未布景模型的 extent，使腕部近景和原 RGBD 距离口径保持一致。

`environment_profile` 随配置写入 HDF5 并参与模型签名；网格和贴图内容也参与
可移植签名。原始 Episode 未记录该字段时默认 `legacy`，历史产品场景的模型
签名不变，旧柱体场景仍由原 `object_scene` 兼容逻辑选择。需要手动恢复旧布景，
将配置中的 `environment_profile` 改为 `"legacy"`。

## 验证

```bash
MUJOCO_GL=egl python scripts/verify_dining_scene.py
python scripts/validate_episode.py outputs/warm_dining_episode.hdf5

MUJOCO_GL=egl PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH="$PWD:$PWD/tests" \
  python -m pytest -q --import-mode=importlib
```

当前默认任务在两个布景中均为 243 个控制步、12.15 s，六个阶段均成功。
逐控制步比较的 `qpos`、`qvel`、`ctrl` 与 action 最大差异均为 0。
在阶段边界及每 20 步的采样中，双路相机合计 38 次语义分割比较的任务物体
像素差异为 0；比较覆盖机械臂、夹爪、商品与篮子，RGB 背景和灯光变化是预期效果。
结果保存在 `outputs/warm_dining_preview/validation.json`。
这是当前默认任务的验证，后续改动相机、轨迹或家具摆放后应重新检查。

全套自动化检查为 229 passed、16 subtests passed。上面的测试命令关闭
本机无关 ROS pytest 插件，并同时兼容工程现有的两种测试模块导入方式。
