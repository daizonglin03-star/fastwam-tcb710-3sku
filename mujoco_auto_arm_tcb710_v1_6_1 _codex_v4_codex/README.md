仿真replay
cd "/home/yhn/Documents/dzl/code_git_wam/mujoco_auto_arm_tcb710_v1_6_1 _codex_v3" && \
MUJOCO_GL=glfw python -u main.py replay \
  --episode outputs/fastwam_test.hdf5 \
  --mode state \
  --gui \
  --playback-rate 1 \
  --hold-at-end

# MuJoCo Auto Arm：TCB710 + 4C2 机械臂仿真与 Episode 数据采集

2026-11-02：[FastWAM IK 目标控制修复、契约及测试命令](docs/FASTWAM_TARGET_CONTROL.md)。
新训练使用有版本标识的 7D 完整 IK 目标，消除对专家重置事件的在线依赖。

基于 MuJoCo 的独立机械臂仿真项目，提供 **TCB710 七轴机械臂 + 4C2 联动夹爪**的自动抓取放置、末端运动控制、双视角数据采集、物理状态回放与批量数据管理，同时保留 Panda / robosuite 兼容后端。

当前软件版本为 **v1.6.8**，以 [pyproject.toml](pyproject.toml) 为准。工程目录名称中的 `v1_6_1` 是历史名称，不代表当前代码版本。

当前默认场景已替换为 `1028.zip` 提供的三个盒装商品，并在原绿色目标区域放置了上传的藤编水果篮；机械臂对侧新增两把左右对称、落在地面上的 Laila 餐椅。商品、篮子和椅子均保留视觉模型，商品与篮子有物理部件，椅子有低面数碰撞代理。默认场景不再生成红色柱体或绿色目标方块。资产说明见 [三商品场景](docs/PRODUCT_SCENE.md)、[篮子场景](docs/BASKET_SCENE.md) 和 [椅子场景](docs/CHAIR_SCENE.md)。

已加入 [温馨餐厅布景](docs/WARM_DINING_SCENE.md)：默认配置与推荐快速配置启用约 6.2 × 5.2 m 的暖木色餐厅，使用提供的橡木、柚木餐边柜、相框和盆栽资产；桌面抓取物理保持原样，历史 Episode 自动使用原布景。预览见 `outputs/warm_dining_preview/room_detail.png`。

已加入 [4C2 红柱穿模修复](README_4C2_COLLISION_FIX.md)：新采集默认启用各连杆 CAD 凸包碰撞，并调整抓取高度以留出掌部间隙；文档包含真实仿真对比图和验证视频。

新增 [碰撞停止、STEP 腕部相机与运动提速](README_COLLISION_REALSENSE_FAST.md)：使用 `configs/tcb710_realsense_fast.json` 采集，当前腕部相机从正面观察左右夹指夹持红柱，支架总成绕法兰轴旋转 90°，验证任务耗时 12.10 s。相机与提供的 STEP 支架保持固定安装关系；支架限位与当前机器人外壳 CAD 仍有安装干涉，详见装配剖面和限制。

> 当前输出标准：[单文件 HDF5 格式与命令](README_HDF5.md)。推荐 `configs/tcb710_realsense_fast.json`，正面腕部相机、快速运动、碰撞保护；每条任务只输出一个 HDF5。旧 outputs 数据已清空，专题文档中的旧图像、视频和报告链接属于历史记录。

2026-10-26 逐项复查：[用户修改要求核查记录](REVIEW_USER_CHANGES_20261026.md)。主采集流程已验证，报告列出修改文件、实测数据，以及尚存的 CAD 装配干涉、旧预设和最小字段口径问题。

全局相机已调整为桌面另一侧的斜俯视，突出取物、搬运和放置区域。最新数据：[episode_003_rgbd.hdf5](outputs/episode_003_rgbd.hdf5)，包含两路 RGB 及逐像素对齐的米制深度。直接查看：`python main.py view --episode outputs/episode_003_rgbd.hdf5`，追加 `--depth` 查看深度。

## 目录

- [1. 功能与适用范围](#1-功能与适用范围)
- [2. 目录结构与执行流程](#2-目录结构与执行流程)
- [3. 环境与安装](#3-环境与安装)
- [4. 快速开始](#4-快速开始)
- [5. 配置与命令行参数](#5-配置与命令行参数)
- [6. 任务、自由控制与桌面面板](#6-任务自由控制与桌面面板)
- [7. 采集模式与数据格式](#7-采集模式与数据格式)
- [8. 物理回放](#8-物理回放)
- [9. 批量采集、审计与时序索引](#9-批量采集审计与时序索引)
- [10. 腕部相机与视角预览](#10-腕部相机与视角预览)
- [11. 模型与抓取诊断工具](#11-模型与抓取诊断工具)
- [12. 测试与已有验证结果](#12-测试与已有验证结果)
- [13. 常见问题与实现边界](#13-常见问题与实现边界)
- [14. 专题文档](#14-专题文档)

## 1. 功能与适用范围

| 能力 | 说明 |
| --- | --- |
| TCB710 原生仿真 | 从随项目提供的 URDF / STL 构建 MJCF，使用官方 `mujoco` Python 绑定 |
| 4C2 联动夹爪 | 6 个转动关节、5 个 mimic 约束、1 个夹爪驱动，与机械臂共同参与动力学仿真 |
| 自动抓取放置 | `APPROACH → GRASP → LIFT → TRANSFER → LOWER → RELEASE` 六个阶段 |
| 参数化控制 | 单个末端位置、多路点、JSON 指令序列、终端交互控制 |
| 双视角采集 | 外部相机与腕部相机，Episode 模式下原生 640×480、20 Hz |
| Episode 数据 | 一个 HDF5：双路无损 RGB 和深度、实测关节、末端 XYZ + XYZW 四元数、时间戳及回放状态 |
| MuJoCo 回放 | 恢复保存的物理状态并测量轨迹偏差；历史含控制输入的数据支持 Action Replay |
| 数据管理 | 多进程采集、结果分类、完整性审计、按 Episode 划分时序窗口 |
| Panda 兼容 | 通过单独安装的旧版 robosuite `IK_POSE` 接口运行 |

控制器采用脚本化技能和几何 / IK 控制，不包含神经网络推理、自然语言任务规划或通用避障规划。TCB710 后端无需 ROS、robosuite 或其他历史工程源码。

## 2. 目录结构与执行流程

```text
.
├── main.py                          # CLI 入口
├── launcher.py                      # Tk 参数启动器
├── control_panel.py                 # Tk 自由控制面板
├── replay_panel.py                  # Tk 物理回放面板
├── pyproject.toml                   # 包信息、基础依赖和命令行入口
├── requirements.txt                 # 历史 Panda 路线的基础依赖说明
├── requirements_tcb710.txt           # TCB710 原生 MuJoCo 依赖
├── assets/
│   ├── tcb710/                      # TCB710 URDF 与 STL
│   └── gripper_4c2/                 # 4C2 URDF、STL 与参考 CAD
├── configs/                         # 任务和录制配置
├── autoarm/
│   ├── cli.py                       # plan / doctor / run / live / replay / view
│   ├── config.py                    # 默认参数、配置合并与校验
│   ├── runner.py                    # 任务编排、结果判定、异常收尾
│   ├── executor.py                  # 步进、限时、世界布局、运动执行
│   ├── commands.py                  # JSON 与终端指令协议
│   ├── skills.py                    # 六阶段技能及 4C2 抓取保护
│   ├── sim_env.py                   # 后端选择及统一观测接口
│   ├── tcb710_model.py              # TCB710 MJCF 生成
│   ├── gripper_4c2.py               # 夹爪模型、联动约束、腕部相机
│   ├── tcb710_env.py                # 原生 MuJoCo 环境、IK 与 Action 接口
│   ├── tcb710_control.py            # 基于质量矩阵的关节伺服
│   ├── contact_profiles.py          # 接触求解器实验预设
│   ├── hdf5_episode.py              # 单文件双路 RGBD / 末端四元数 / 状态
│   ├── hdf5_viewer.py               # 直接播放 HDF5 画面
│   ├── recorder.py                  # 历史视频、CSV、事件与 HTML 报告
│   ├── capture.py                   # H.265、无损 RGB 与数值流
│   ├── physics_trace.py             # 逐步物理状态保存 / 恢复
│   ├── replay.py                    # State / Action Replay 与误差报告
│   └── pose_utils.py                # 位姿与四元数运算
├── scripts/                         # 采集、审计、导出与诊断工具
├── tests/                           # 自动化回归测试
└── outputs/                         # Episode、批次与派生结果，已加入 .gitignore
```

执行链路：

```text
JSON 配置 + CLI / 桌面面板
          ↓
config → runner → executor / commands → skills
                         ↓
                      sim_env
                         ├─ TCB710Env → 原生 MuJoCo + 本地 URDF/STL
                         └─ Panda     → 已安装的 robosuite / IK_POSE
                         ↓
                 recorder / capture / physics_trace
                         ↓
                  Episode → 校验 / 回放 / 数据索引
```

TCB710 使用笛卡尔阻尼最小二乘 IK 生成关节目标，内环通过当前质量矩阵与偏置补偿计算力矩，并限制速度、加速度和力矩。控制观测频率为 **20 Hz**；当前 MJCF 物理步长为 **0.0025 s**，每个控制步包含 20 个物理子步。

## 3. 环境与安装

### 3.1 TCB710 推荐环境

推荐 Ubuntu / Linux、Python **3.10 或 3.11**，以及可用的 OpenGL 渲染后端。`pyproject.toml` 声明 Python ≥3.8，但部分测试使用了更新的 Python 语法，首次安装优先使用推荐版本。

从工程根目录执行：

```bash
conda create -n tcb710_sim python=3.11 -y
conda activate tcb710_sim

python -m pip install -r requirements_tcb710.txt
python -m pip install -e .
```

主要依赖如下：

| 依赖 | 仓库声明 / 用途 |
| --- | --- |
| `numpy` | TCB710 requirements 为 `>=1.23,<2.0` |
| `mujoco` | `>=2.3.7,<4.0`，官方 Python 绑定，不是 `mujoco-py` |
| `opencv-python-headless` | `>=4.5,<5`，图像与视频处理 |
| `h5py` | `>=3.8,<4`，单文件流式读写与无损压缩 |
| FFmpeg / FFprobe | 仅历史 Episode / SkillWM 视频模式需要 |
| Tkinter | 仅三个桌面面板需要 |
| robosuite 与兼容 IK 依赖 | 仅 Panda 后端需要 |

`pip install -e .` 只安装包元数据中的基础依赖，**不能代替**安装 `requirements_tcb710.txt`。模型和默认配置按源码相对路径查找，建议保留完整目录并使用 editable 安装，不要只拷贝 `autoarm/`。

安装后也可以使用 `mujoco-auto-arm` 命令代替 `python main.py`，例如 `mujoco-auto-arm --help`。

Ubuntu 可按需补充系统组件：

```bash
sudo apt update
sudo apt install -y ffmpeg libgl1 libglfw3
```

检查视频工具：

```bash
ffmpeg -version
ffprobe -version
ffmpeg -hide_banner -encoders | rg libx265
```

### 3.2 无窗口渲染

`--headless` 关闭交互窗口，采集仍需要离屏渲染。具备相应驱动的 GPU 环境通常可使用：

```bash
export MUJOCO_GL=egl
```

CPU 离屏渲染可尝试安装 `libosmesa6` 后使用 `MUJOCO_GL=osmesa`。打开 GUI 时需要有效桌面会话，可取消上述离屏设置后使用系统窗口后端。GPU 不是控制算法的必需依赖，实际渲染方式取决于本机驱动。

### 3.3 Panda 兼容环境

Panda 后端需要提供 `robosuite.controllers.load_controller_config(default_controller='IK_POSE')` 的兼容版本及其 IK 依赖；直接安装最新版 robosuite 不保证兼容。可使用独立的、已经验证过该接口的环境。

```bash
python main.py doctor --config configs/panda_capture_legacy.json --headless --probe
python main.py run --config configs/panda_capture_legacy.json \
  --headless --output outputs/panda_capture_001
```

该配置虽然名为 `panda_capture_legacy.json`，其录制模式实际为完整 `episode`；`legacy` 在这里指 Panda 兼容路线。

## 4. 快速开始

以下命令均从工程根目录执行；示例输出路径首次使用时应不存在，重复实验请更换后缀。

### 4.1 预览参数，不启动 MuJoCo

```bash
python main.py plan \
  --config configs/skillwm_capture_fast_wrist_wide.json \
  --contact-profile elliptic5_noslip2
```

`plan` 合并并验证配置，不需要创建 MuJoCo 环境。

### 4.2 检查依赖与真实场景

```bash
python main.py doctor \
  --config configs/skillwm_capture_fast_wrist_wide.json \
  --contact-profile elliptic5_noslip2 --headless --probe
```

不加 `--probe` 时主要检查依赖与模型生成；加上后会创建 / 重置环境，检查两个 `[480,640,3]` 相机观测、4C2 关节及驱动顺序，并执行一个真实控制动作。

### 4.3 采集、查看与回放

```bash
MUJOCO_GL=egl python main.py run \
  --config configs/tcb710_realsense_fast.json \
  --headless --output outputs/episode_002.hdf5

python scripts/validate_episode.py outputs/episode_002.hdf5
python main.py view --episode outputs/episode_002.hdf5

MUJOCO_GL=egl python main.py replay \
  --episode outputs/episode_002.hdf5 --mode state --headless
MUJOCO_GL=glfw python main.py replay \
  --episode outputs/episode_002.hdf5 --mode state --gui --hold-at-end
```

每条任务只有一个文件；省略扩展名会自动补上 `.hdf5`。默认回放仅在终端显示误差，不产生报告文件。任务成功与数据完整性分别由根属性 `success`、`complete` 表示。

## 5. 配置与命令行参数

### 5.1 选择配置文件

| 文件 | 用途 / 关键差异 |
| --- | --- |
| `configs/default.json` | 默认六阶段任务；TCB710、`hdf5`、640×480、正面相机、快速运动、GUI 开启 |
| `configs/skillwm_capture.json` | 完整 Episode；`proven` 抓取时序；原腕部视角 |
| `configs/skillwm_capture_fast.json` | 完整 Episode；`adaptive` 抓取时序；原腕部视角 |
| `configs/skillwm_capture_fast_wrist_wide.json` | 完整 Episode；`adaptive`；`gripper_wide` 腕部视角 |
| `configs/tcb710_waypoints.json` | TCB710 三个末端路点及完整 Episode 采集 |
| `configs/panda_capture_legacy.json` | Panda 后端及完整 Episode 采集 |
| `configs/skillwm_boundary_legacy.json` | 历史 `skillwm` 模式，按指定 Skill 保存 Before / After 窗口 |
| `configs/move_eef.json`、`configs/waypoints.json` | 早期末端运动示例，使用前核对坐标与所选机器人 |
| `configs/free_task.json` | 自定义指令序列任务 |
| `configs/free_commands.json` | 独立指令列表，用于 `--commands-file`，不是完整配置文件 |

配置优先级为：`autoarm/config.py` 中的 `DEFAULT` → JSON 文件 → CLI 覆盖。未知字段会报错；部分 JSON 只写差异项，因此不能仅凭文件中缺少 `robot` 等字段判断最终值，使用 `plan` 查看实际参数。

配置分为四组，可复制现有配置后修改：

| 配置组 | 主要内容 |
| --- | --- |
| `simulation` | 后端、种子、GUI、相机、接触预设、控制步与墙钟时间限制 |
| `recording` | HDF5 录制模式、两路深度、Skill 元数据及物理状态保存；旧模式保留视频参数 |
| `task` | 任务类型、源 / 目标位置、末端路点、指令序列与阶段列表 |
| `motion` | 速度比例、位置容差、接近 / 提升 / 转移间隙与抓取时序 |

例如 `motion.pos_tol` 默认是 `0.012 m`，`task.target_xy_tolerance_m` 默认是 `0.06 m`；这两者分别用于末端运动与最终物体目标检查。若缩短 `task.skills`，抓取放置任务只允许使用六阶段列表的连续前缀，完成后记录为部分任务，不计作完整搬运成功。

推荐配置 `tcb710_realsense_fast.json` 和默认 CLI 配置均使用 `elliptic5_noslip2`。其他历史配置可能继承 `baseline`，可用 `plan` 查看合并结果。

### 5.2 抓取时序与接触预设

`motion.grasp_speed_profile` 有两种取值，仅在 JSON 中配置：

- `proven`：默认，保留较长的微动与保持时序，可作为回退基线。
- `adaptive`：在接触、跟随、滑移等条件满足时提前结束部分微动等待，用于 `*_fast*.json`。

TCB710 的 GRASP 包含接近 / 下降检查、闭爪预压与分段试提升。试提升总目标为 25 mm，最终要求实际末端上升至少 22.5 mm、物体跟随至少 90%、最终滑移不超过 2.5 mm、瞬时滑移不超过 4.5 mm，并满足双侧接触等保护条件。具体阈值及判定以 `autoarm/skills.py` 为准。

| `simulation.contact_profile` | MuJoCo 求解器设置 |
| --- | --- |
| `baseline` | 基础设置，保留历史行为 |
| `elliptic5` | `cone=elliptic`、`impratio=5` |
| `elliptic5_noslip2` | 在 `elliptic5` 基础上添加 `noslip_iterations=2` |

这些是仿真接触实验预设，会影响物体滑移和任务结果，不能视为已标定的硬件物理参数。预设保存在 Episode 配置中，Replay 使用原 Episode 的配置重建场景。

### 5.3 常用命令行参数

```bash
python main.py --help
python main.py run --help
python main.py replay --help
```

| 参数 | 含义 |
| --- | --- |
| `--config FILE` | 配置文件，默认 `configs/default.json` |
| `--robot TCB710\|Panda` | 选择后端；Panda 配置不能启用 TCB710 专用选项 |
| `--task TYPE` | `pick_place_can`、`move_to_pose`、`waypoints`、`command_sequence`、`live_control` |
| `--seed N` | 非负随机种子 |
| `--gui` / `--headless` | 打开 / 关闭交互窗口，二者互斥 |
| `--output DIR` | 新实验目录；`run`、`live`、`replay` 支持 |
| `--speed 0.1..1.0` | IK 目标运动速度比例 |
| `--playback-rate 0..5` | `run/live` 的 GUI 时间显示速率，0 为不限速 |
| `--max-control-steps N` | 控制步上限，1..100000 |
| `--max-wall-seconds S` | 墙钟时间上限，10..86400 秒 |
| `--gui-hold-seconds S` | 任务结束后保持窗口的时间，0..60 秒 |
| `--source-xy X,Y` | 物体初始世界坐标 XY，单位米 |
| `--target-xy X,Y` | 目标世界坐标 XY，单位米 |
| `--target-offset X,Y` | 相对默认目标位置的偏移，单位米 |
| `--eef-target X,Y,Z` | `move_to_pose` 的末端目标 |
| `--waypoints 'X,Y,Z;X,Y,Z'` | 多个末端目标，最多 32 个 |
| `--commands-file FILE` | 读取 JSON 指令，并切换为 `command_sequence` |
| `--contact-profile NAME` | TCB710 接触求解器预设 |
| `--recording-mode hdf5\|legacy\|skillwm\|episode` | 录制模式 |
| `--camera-size N` | 未指定宽高时的方形图像尺寸，128..512 |
| `--camera-width W --camera-height H` | 成对设置原生渲染尺寸；Episode / SkillWM 固定为 640×480 |
| `--h265-crf 0..51` | H.265 编码质量参数，默认 26 |
| `--lossless-stride-steps N` | 无损 RGB 采样间隔，默认 5 个控制步 |
| `--no-video` | 仅适用于 `legacy` 模式；Episode / SkillWM 要求启用视频 |

`--speed` 改变运动目标推进方式，`--playback-rate` 改变 GUI 播放节奏。所有 XYZ 参数单位为米、使用世界坐标；路点和 `--eef-target` 指的是末端位置。

`target_xy_world` 和非零 `target_offset_xy` 在 JSON 中不能同时设置。物体和目标位置还会在运行时接受场景边界检查。`wrist_camera_profile` 和 `grasp_speed_profile` 当前没有独立 CLI 开关，请修改 JSON。

## 6. 任务、自由控制与桌面面板

### 6.1 自动任务与末端运动

TCB710 默认场景中，源位置中心约为 `(0.17, -0.27)`，目标位置中心约为 `(0.17, 0.27)`，桌面高度为 `0.74 m`。可以在有效区域内调整初始位置和目标，例如：

```bash
python main.py run --config configs/skillwm_capture_fast.json \
  --contact-profile elliptic5_noslip2 \
  --source-xy 0.17,-0.27 --target-offset 0.01,0.00 \
  --headless --output outputs/custom_pickplace_001
```

单个末端目标：

```bash
python main.py run --config configs/skillwm_capture.json \
  --task move_to_pose --eef-target 0.12,0.00,1.05 \
  --headless --output outputs/eef_goal_001
```

多个末端路点：

```bash
python main.py run --config configs/tcb710_waypoints.json \
  --headless --output outputs/waypoints_001
```

上层位置任务保持已有姿态参考，不提供任意姿态目标的通用规划接口。JSON / CLI 边界检查不能保证目标可达或路径无碰撞。

### 6.2 JSON 指令序列

支持 `move_xyz`、`move_delta`、`path`、`gripper`、`hold`、`skill` 和 `check`。以下内容可保存为 `configs/my_commands.json`：

```json
{
  "commands": [
    {"action": "move_xyz", "xyz": [0.12, 0.0, 1.05], "speed": 0.5},
    {"action": "move_delta", "delta_xyz": [0.0, 0.0, 0.03], "speed": 0.3},
    {"action": "gripper", "state": "open", "steps": 20},
    {"action": "hold", "steps": 10},
    {"action": "check", "condition": "eef_near", "xyz": [0.12, 0.0, 1.08], "tolerance_m": 0.03}
  ]
}
```

```bash
python main.py run --config configs/skillwm_capture.json \
  --commands-file configs/my_commands.json \
  --headless --output outputs/commands_001
```

指令文件也可直接使用 JSON 列表。默认指令失败后终止；可通过 `on_failure: "continue"` 继续后续指令，但此前的失败仍计入结果。执行 `gripper close` 只表示闭爪动作完成，抓取状态需另行检查。

### 6.3 终端交互控制

```bash
python main.py live --config configs/skillwm_capture_fast_wrist_wide.json \
  --contact-profile elliptic5_noslip2 \
  --gui --playback-rate 1 --output outputs/live_001
```

在启动终端输入：

```text
help
status
move 0.12,0.00,1.05 0.5
delta 0,0,0.03 0.3
open 20
close 20
hold 10
speed 0.5
skill APPROACH
check can_grasped
halt
quit
```

上述为指令语法示例，请按任务状态选择执行。`halt` 请求中断当前仿真运动；`quit` 结束会话。输入通过本地标准输入传递，MuJoCo 步进与渲染保持在主线程，没有网络控制服务。

### 6.4 可选桌面界面

```bash
python launcher.py
python control_panel.py
python replay_panel.py
```

三个命令分别启动参数表单、自由控制面板和回放面板。面板通过子进程调用同一 CLI，日志分别参考界面及 `last_launcher.log` / `live_panel.log`。需要 Tkinter 和桌面显示环境。

`launcher.py` 沿用默认配置；需要复现实验中的接触 / 相机预设时，优先使用显式配置的 CLI。`control_panel.py` 可以选择配置文件。

## 7. 采集模式与数据格式

默认 `hdf5`，所有标准采集预设均采用单文件格式。完整字段、类型、对齐约定和 Python 示例见 [README_HDF5.md](README_HDF5.md)。

| 字段 | 形状 |
| --- | --- |
| `cameraColor/external`、`cameraColor/wrist` | 各 `[F,480,640,3]`，uint8 RGB |
| `cameraDepth/external`、`cameraDepth/wrist` | 各 `[F,480,640]`，float32，光轴 Z 深度，米，0 为无效背景 |
| `eef_pose` | `[F,7]`，XYZ（米）+ XYZW |
| `joint` | TCB710 为 `[F,8]`，七轴 + 夹爪关节角 |
| `motion_timestamp`、`image_timestamp` | 各 `[F]`，仿真秒 |
| `skill_id` | 可选 `[F]`，技能名称映射为属性 |
| `state/simulation/*` | MuJoCo 场景状态，供 simreplay 使用 |

`F=N+1`，包含初始观测，N 是根属性 `control_steps`。末端仅保存 `[x,y,z,qx,qy,qz,qw]`；新 HDF5 不保存 `action`、`action_timestamp` 或控制器重置事件。RGB 和深度使用逐帧分块无损压缩，原始帧不加字幕、不补结束保持帧。深度默认启用（`recording.save_depth=true`），与同路 RGB 及 `image_timestamp` 对齐；追加 `view --depth` 可查看伪彩色深度，保存值仍为原始 float32 米值。结果和重建配置直接存储为 HDF5 属性。旧 RGB 文件保持兼容，需重新采集才能获得深度。

仅显式选择历史 `legacy`、`episode`、`skillwm` 模式时继续输出旧视频与辅助文件。旧视频、NPZ、PNG 工具文档描述的格式只适用于这些兼容模式。

## 8. 物理回放

### 8.1 两种回放语义

| 模式 | 行为 | 适用场景 |
| --- | --- | --- |
| `state` | 逐步恢复保存的 MuJoCo 物理状态，不在样本间重新积分 | 检查历史姿态、暂停、倒退、跳转 |
| `actions`（历史数据） | 从初始状态重新执行旧文件保存的 Action，实际重新积分物理 | 检查历史动力学与控制轨迹复现偏差 |

新 HDF5 使用 `state` 回放，`actions` 仅适用于含控制输入的旧文件。State Replay 需要 HDF5 中的 `state/simulation`（旧格式为 `physics_states.npz`）。缺少物理状态的旧 Episode 只能尝试近似 Action 重演。Action Replay 会检查 Action 维度与控制器版本；引擎、模型、接触参数或控制器差异都可能导致偏差，不能仅凭种子相同保证一致。

### 8.2 GUI 暂停与跳转

```bash
python main.py replay --episode outputs/episode_001.hdf5 \
  --mode state --gui --pause-at-start --hold-at-end
```

在启动终端输入回放指令：

```text
resume
pause
next
prev
seek 100
speed 2
status
quit
```

回放指令通过终端标准输入接收，也可以使用 `replay_panel.py`。倒退主要用于 State 模式；Action 模式不能直接回退到已经积分过的历史步。

Replay 额外支持 `--start-step`、`--end-step`、`--tolerance-mm` 和 `--output`。其 `--playback-rate` 范围是 **0.05..10**，与 `run/live` 不同，不能设置为 0。

### 8.3 结果与兼容检查

HDF5 回放默认在终端显示结果。显式指定 `--output` 时才导出 `replay_summary.json` 和 `trajectory_comparison.csv`。旧目录格式仍默认导出报告。通过条件是回放完整完成且 `trajectory_within_tolerance=true`；默认位置容差为 2 mm，并检查姿态、时间及可获得的物体位置偏差。

回放使用保存的机器人、接触预设和相机预设，并校验模型 / 数据签名。`--allow-model-mismatch` 仅供诊断，使用该选项后的结果不能作为严格复现通过的依据。


HDF5 回放默认只显示终端结果；只有显式传入 `--output` 才导出 JSON/CSV 报告。

## 9. 批量采集、审计与时序索引

当前批量采集也只保存每条任务的 HDF5，默认不保存批次 JSON 或日志。下列 NPZ/PNG 审计、时序索引及导出命令用于旧格式；HDF5 使用第 4 节的校验、查看与回放命令。

批量采集通过独立 Python 子进程运行各条 Episode。当前 `collect_batch.py` 要求 TCB710、`hdf5` 或旧 `episode` 模式、`adaptive` 抓取以及保存物理状态，因此使用 `*_fast*.json`。

### 9.1 预览与小批量采集

```bash
python scripts/collect_batch.py \
  --config configs/skillwm_capture_fast_wrist_wide.json \
  --out outputs/pilot_001 --episodes 3 --workers 2 \
  --contact-profile elliptic5_noslip2 --source-jitter-mm 0 --dry-run
```

去掉 `--dry-run` 执行实际采集：

```bash
python scripts/collect_batch.py \
  --config configs/skillwm_capture_fast_wrist_wide.json \
  --out outputs/pilot_001 --episodes 3 --workers 2 \
  --contact-profile elliptic5_noslip2 --source-jitter-mm 0
```

`--dry-run` 只打印计划，不创建批次目录。批量脚本会将 `--contact-profile` 传给每个子进程，默认值为 `elliptic5_noslip2`；这一默认值与单次 `main.py run` 不同。

### 9.2 审计、建立索引与抽样回放

```bash
python scripts/audit_dataset.py \
  --batch outputs/pilot_001 --out outputs/audit_pilot_001

python scripts/build_temporal_index.py \
  --batch outputs/pilot_001 --out outputs/temporal_pilot_001.jsonl \
  --clip-len 8 --hop-samples 4 --split auto

python scripts/replay_batch.py \
  --batch outputs/pilot_001 --out outputs/replay_pilot_001 \
  --mode both --only-success --limit 3 --workers 1
```

批次目录包含 `batch_plan.json`、`batch_summary.json`、`batch_totals.json`、`epNNNNNNN/` 和每条 Episode 的运行日志。审计输出包含 `audit_summary.json` 与 `audit_episodes.csv`；时序索引输出 JSONL 及同名 `.summary.json`。建议把审计、索引与回放输出放在原始 Episode 目录之外。

`audit_dataset.py --quick` 跳过完整 PNG / 哈希 / FFprobe 校验，适合快速排查；正式检查使用不带该选项的命令。

### 9.3 增加物理场景变化

TCB710 的默认物体位置是确定的，**只修改 `--seed` 不会自动改变物体 XY**。例如：

```bash
python scripts/collect_batch.py \
  --config configs/skillwm_capture_fast_wrist_wide.json \
  --out outputs/train_batch_001 --episodes 24 --workers 4 \
  --start-episode-id 200000 --seed 20261023 \
  --contact-profile elliptic5_noslip2 --source-jitter-mm 10
```

可用参数包括 `--source-center`、`--target-center`、`--source-jitter-mm`（0..30）、`--target-jitter-mm`（0..20）和 `--timeout-seconds`（默认 1200）。扰动是在对应中心的每个 XY 轴上均匀采样 `±毫米值`，会改变物理任务条件，需要重新观察成功率。

`--workers` 范围为 1..24，脚本默认 24。每个进程有独立渲染环境并写入 HDF5；首次明确设置 1 或 2，再按 CPU、内存、显存及驱动承载能力增加。

### 9.4 时序样本与结果标签

默认 8 帧窗口对应 `[t-35,t-30,...,t]` 控制步，跨度为 **1.75 s 仿真时间**。`--hop-samples 4` 在默认 PNG 间隔下约每秒生成一个新窗口。索引要求真实不同时间点且等间隔；默认过滤任一相机在整段中完全不变的窗口，以及末帧补采导致的非等间隔窗口。可用 `--include-static` 保留静态窗口。

| 批次分类 | 含义 |
| --- | --- |
| `success` | 完整任务通过 |
| `observed_failure` | 已观察到的 Skill / 任务失败 |
| `censored` | 超时、中断或只完成部分阶段 |
| `technical_error` | 仿真、录制、启动或数据缺失等技术异常 |

`censored` 和 `technical_error` 不应直接当作物理失败负样本。索引中的 `episode_task_success` 是整条 Episode 的终局信息；若用于未来失败预测，需要按失败发生时间与输入窗口的关系另行构造标签。

`--split auto` 按 Episode ID 哈希划分约 70% / 15% / 15% 的 train / calibration / test。训练与校准批次应使用不同目录、互不重复的 Episode ID / 种子和实际场景变化，再显式指定 `--split train` 或 `--split calibration`。同一 Episode 的重叠窗口和派生相机视图应留在同一集合。

### 9.5 导出单个 8 帧片段

```bash
python scripts/extract_episode_clip.py outputs/tcb710_capture_001 \
  --end-step 35 --clip-len 8 --stride-steps 5 \
  --out outputs/capture_001_clip.npz
```

输出 `external_rgb`、`wrist_rgb`，默认形状均为 `(8,480,640,3)`，以及 `control_steps` 和 `sim_time_s`。只能选择已经保存为无损 PNG 的控制步；缺失帧会报错，不通过重复帧补足。

## 10. 腕部相机与视角预览

`simulation.wrist_camera_profile` 支持：

| 预设 | 说明 |
| --- | --- |
| `legacy` | 原近距离腕部相机，垂直视场角 68°，兼容旧 Episode |
| `gripper_wide` | 后撤侧视，垂直视场角 80°，用于观察双夹指与物体 |

`gripper_wide` 的相机位置为 4C2 `base_link` 坐标下的 `[0.070,-0.080,0.045] m`，朝向 `[0,0,0.158] m`。这是虚拟相机预设；缺少相机字段的历史配置按 `legacy` 处理。

可以直接利用已有 Episode 的物理状态比较两种视角：

```bash
python scripts/wrist_camera_preview.py \
  --episode outputs/tcb710_capture_001 \
  --out outputs/wrist_preview_001 --steps 0,49,100 --all-frames
```

选择的控制步须在 Episode 范围内。输出包括相机对照图、选定步截图、`camera_preview_report.json`；`--all-frames` 还会生成新视角 H.265 视频和采样 PNG，去掉它可仅生成选定截图。

该工具恢复历史状态重新渲染，不重新执行抓取。结果是原 Episode 的派生相机视图，不能计作一条独立新 Episode。若需要正式采集新视角数据，直接运行 `configs/skillwm_capture_fast_wrist_wide.json`。

## 11. 模型与抓取诊断工具

| 脚本 | 用途 |
| --- | --- |
| `audit_tcb710_model.py` | 审计 URDF、网格、惯性与夹爪联动 |
| `export_tcb710_mjcf.py` | 导出生成的 MJCF |
| `smoke_4c2_gripper.py` | 真实 MuJoCo 中检查夹爪闭合 / 张开与指尖间距 |
| `check_tcb710_servo_episode.py` | 检查 Episode 中的伺服运动、饱和等迹象 |
| `diagnose_joint_stall.py` | 分析关节停滞与运动异常 |
| `diagnose_grasp_episode.py` | 分析抓取接触、倾倒与物体偏移 |
| `diagnose_4c2_grip_force.py` | 分析抓取接触力 |
| `diagnose_4c2_vertical_support.py` | 分析垂向支撑与滑移 |
| `ab_4c2_contact_solver.py` | 对不同接触求解器预设分别运行实验 |
| `compare_grasp_times.py` | 对比成功 Episode 的阶段步数与提速结果 |
| `export_keyframes_npz.py` | 历史 SkillWM 窗口导出，完整 Episode 用 `extract_episode_clip.py` |

调用示例：

```bash
python scripts/audit_tcb710_model.py --out outputs/tcb710_model_audit.json
python scripts/export_tcb710_mjcf.py --out outputs/tcb710_scene.xml
python scripts/smoke_4c2_gripper.py --steps 25
python scripts/check_tcb710_servo_episode.py outputs/tcb710_capture_001 --strict
python scripts/diagnose_4c2_grip_force.py outputs/tcb710_capture_001 --grasp-only
```

运行接触 A/B 实验会实际生成多条 Episode；查看参数后再指定新的输出目录：

```bash
python scripts/ab_4c2_contact_solver.py --help
```

## 12. 测试与已有验证结果

### 12.1 自动化测试

```bash
python -m pip install pytest
MUJOCO_GL=egl python -m pytest tests -q
```

测试覆盖配置校验、位姿运算、指令协议、录制 / 时间对齐、回放接口、TCB710 模型与伺服、4C2 抓取保护、数据工具和相机预设等。很多测试使用简化环境或模拟接口，因此不能代替真实 MuJoCo 完整任务与批量采集验证。

若出现 `ModuleNotFoundError: No module named 'tests.test_grip_hold_v165'`，可能是环境中第三方同名 `tests` 包遮蔽了本地目录。可在工程根目录显式绑定本地测试目录后运行，不修改源码：

```bash
MUJOCO_GL=egl PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python - <<'PY'
from pathlib import Path
import sys
import types
import pytest

local_tests = types.ModuleType("tests")
local_tests.__path__ = [str(Path("tests").resolve())]
sys.modules["tests"] = local_tests
sys.exit(pytest.main(['-q', 'tests']))
PY
```

### 12.2 当前工作区核验记录

当前 [episode_003_rgbd.hdf5](outputs/episode_003_rgbd.hdf5) 是双路 RGBD 成功任务：246 个控制步、四路图像各 247 帧、12.30 秒。现有三份样例已同步为 v2，仅保留末端 XYZ + XYZW 四元数，移除控制输入及其配套记录。迁移前后保留的全部数组逐项 SHA256 一致，所有 RGB/深度数据块及时间对齐校验通过。

全套 **179 tests、16 subtests 通过**，覆盖新四元数格式保存、损坏检测、状态回放、历史 v1 动作回放及既有控制功能。使用 `tcb710_sim` 环境完整采集一次新 RGBD 任务，末端、关节、qpos/qvel 及时间戳与当前样例逐项一致。新文件与三份样例的 State Replay 全部通过，末端位置最大误差约 0.893 mm，在 2 mm 容差内。

## 13. 常见问题与实现边界

| 现象 | 排查方式 |
| --- | --- |
| `No module named mujoco` | 使用当前解释器安装 `requirements_tcb710.txt`；核对 `python` 与 `pip` 所属环境 |
| 找不到 `IK_POSE` / `load_controller_config` | 这是 Panda 兼容接口问题，检查 robosuite 版本；TCB710 使用原生后端 |
| GLFW / EGL / OpenGL 初始化失败 | GUI 核对桌面会话；离屏核对 `MUJOCO_GL=egl`、驱动或 OSMesa；无窗口仍需渲染 |
| 缺少 `libx265` / `ffprobe` | 安装具备 HEVC 编码能力的 FFmpeg，使用 `doctor` 检查 |
| `Output already exists` | 使用新的输出目录；运行器拒绝覆盖原始实验 |
| `Episode capture requires native 640x480` | 同时设置 `camera_width=640`、`camera_height=480`，或使用采集预设 |
| `--no-video` 被拒绝 | 改用 `legacy` 模式；Episode / SkillWM 录制不支持关闭视频 |
| 抓取滑移或 GRASP 失败 | 先检查接触预设、`skill_results`、`failure_reason`，再运行力与支撑诊断脚本 |
| 旧 Episode 无法 State Replay | 检查是否保存 `physics_states.npz`；没有物理状态时不能精确恢复历史状态 |
| Replay 模型 / 控制器签名不匹配 | 使用对应模型、资源、接触 / 相机预设和兼容控制器；不要直接当作轨迹通过 |
| `tests.test_grip_hold_v165` 导入失败 | 使用第 12 节的本地测试目录绑定命令 |
| 桌面面板提示缺少 Tk | 在对应 Python / conda 环境安装 Tk；系统 Python 可按需安装 `python3-tk` |

当前模型与控制还有以下边界：

- TCB710 与 4C2 的法兰安装变换、相机外参、指尖接触材料和摩擦参数属于仿真设定，尚不能作为真实硬件标定结果。
- 原始 TCB710 URDF 存在末端惯性中心与几何明显偏离、部分 effort / velocity 字段为 0 等待核对项；源 URDF 被保留，关节控制中的软件限幅不等同于厂商硬件额定值。
- 机械臂碰撞体采用简化几何，当前模型未提供完整机械臂自碰撞方案；路点控制没有通用避障保证。
- 六阶段任务面向当前单罐搬运场景；自定义物体、场景、机器人或硬件执行需要另外扩展环境与控制接口。
- 单次成功、模型可加载、数据完整性通过、State Replay 通过和 Action Replay 通过各有不同含义，应分别查看对应报告。

## 14. 专题文档

以下文件记录各阶段实现与实验背景，部分安装路径、版本状态和环境说明属于历史记录；当前统一使用方法以本 README 与实际源码为准。

| 文档 | 内容 |
| --- | --- |
| [TCB710 + 4C2 模型集成](README_TCB710_4C2_v1_6.md) | 夹爪 URDF / STL、MJCF 与模型注意事项 |
| [v1.6.1 控制修复](README_TCB710_v1_6_1_ControlFix.md) | 质量矩阵伺服与力矩饱和诊断背景 |
| [v1.6.2 API 兼容](README_TCB710_v1_6_2_API_Fix.md) | `mj_fullM` / `qM` 接口兼容分支 |
| [v1.6.3 抓取保护](README_v1_6_3_GRASP_GUARD.md) | 抓取过程保护 |
| [v1.6.4 夹持力保护](README_v1_6_4_GRIP_FORCE_GUARD.md) | 在线接触力判定 |
| [v1.6.5 抓取试提升](README_v1_6_5_GRIP_LIFT_HOLD.md) | 预压、试提升与滑移检查 |
| [v1.6.6 接触求解器实验](README_v1_6_6_CONTACT_SOLVER_AB.md) | 接触预设 A/B 对比 |
| [v1.6.7 微提升进展](README_v1_6_7_MICROLIFT_PROGRESS.md) | 强接触下的微动进展判定 |
| [v1.6.8 抓取提速](README_v1_6_8_GRASP_SPEED.md) | proven / adaptive 设计与耗时比较 |
| [腕部相机宽视角](README_v168_WRIST_CAMERA_WIDE.md) | 相机几何与历史状态重渲染 |
| [数据采集与回放工具](README_DataOps_v168.md) | 批量采集、审计、时序索引与标签说明 |
| [物理回放设计](README_Physics_Replay_v1_4.md) | State / Action Replay 原理与接口 |
| [夹持力诊断](README_Grip_Force_Diagnosis.md) | 接触力诊断流程 |
| [历史架构说明](ARCHITECTURE.md) | 早期 Panda 架构与自由控制扩展 |

部分历史中文文档的文件名存在编码乱码，原文件仍保留在根目录；本 README 的主要操作流程不依赖这些文件名。



当前 RGBD 样例 `outputs/episode_003_rgbd.hdf5` 包含 246 个控制步、247 帧观测、12.30 秒数据，采样频率 20 Hz。末端统一保存为 `eef_pose=[x,y,z,qx,qy,qz,qw]`，位置单位米，四元数顺序 XYZW；夹爪实际主动关节角在 `joint` 的最后一列。新采集和现有三份样例均已移除 `action` 及其时间戳、控制器重置事件。完整字段说明见 [EPISODE_003_RGBD_FIELDS.md](EPISODE_003_RGBD_FIELDS.md)。

仿真回放依靠 `state/simulation` 的 qpos、qvel 和辅助物理状态，支持暂停、倒退和跳转。末端四元数作为轨迹观测及回放误差参考。MuJoCo 自由刚体 qpos 内的四元数顺序仍为原生 WXYZ。

```bash
MUJOCO_GL=glfw python main.py replay \
  --episode outputs/episode_003_rgbd.hdf5 --mode state --gui --hold-at-end

python main.py view --episode outputs/episode_003_rgbd.hdf5
python main.py view --episode outputs/episode_003_rgbd.hdf5 --depth
python scripts/validate_episode.py outputs/episode_003_rgbd.hdf5
```

历史 v1 文件仍可读取；只有保留控制输入的历史数据支持 `--mode actions`。
