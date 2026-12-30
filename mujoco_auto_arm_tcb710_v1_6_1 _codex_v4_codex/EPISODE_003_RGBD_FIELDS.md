# episode_003_rgbd.hdf5 字段完整解析

本说明直接依据 outputs/episode_003_rgbd.hdf5 的全部数据集、属性，以及该文件配置重建的 MuJoCo 模型索引编写。索引全部从 0 开始；Python 切片右端不包含在内。2026-10-26 已将数据更新为仅保存末端位置与四元数的 v2 格式，移除 action、action_timestamp 及控制器重置记录；RGBD、末端、关节与物理状态数组保持原值。

## 整体规模与时间对齐

- 15 个 Dataset（实际存储数组的字段）。
- 4 个非根 Group：cameraColor、cameraDepth、state、state/simulation。Group 类似目录，本身不具有数组形状。
- F=247 帧观测、N=246 个控制步，F=N+1。
- RGB、深度和状态均以 20 Hz 记录，每个控制步约 0.05 s，总时间约 12.30 s。
- 物理内部以 2.5 ms 步长积分，但本文件没有保存每个 400 Hz 物理子步的完整状态或力矩。
- 时间来自仿真时钟，不是 Unix 时间或真实拍摄日期。

```text
观测0 --控制步--> 观测1 --控制步--> 观测2 ... 观测246

第 i 个控制步的时间区间 = motion_timestamp[i:i+2]
image_timestamp[i] = motion_timestamp[i]
```

每帧保存的末端轨迹为 eef_pose[i]=[x,y,z,qx,qy,qz,qw]，下一帧为 eef_pose[i+1]；四元数顺序 XYZW。夹爪实际主动关节角在 joint[i,7]。

## 全部数据集一览

| 路径 | 实际形状 | 类型 | 各轴含义 |
| --- | --- | --- | --- |
| /cameraColor/external | (247,480,640,3) | uint8 | 帧、图像行、图像列、RGB 通道 |
| /cameraColor/wrist | (247,480,640,3) | uint8 | 帧、图像行、图像列、RGB 通道 |
| /cameraDepth/external | (247,480,640) | float32 | 帧、图像行、图像列，每像素一个深度 |
| /cameraDepth/wrist | (247,480,640) | float32 | 帧、图像行、图像列，每像素一个深度 |
| /eef_pose | (247,7) | float32 | 帧、末端位置及四元数的 7 个分量 |
| /joint | (247,8) | float32 | 帧、七个机械臂关节角和一个夹爪主动关节角 |
| /motion_timestamp | (247,) | float64 | 每帧状态的仿真时间 |
| /image_timestamp | (247,) | float64 | 每帧四路图像共用的仿真时间 |
| /skill_id | (247,) | int32 | 每帧对应的技能编号 |
| /state/simulation/qpos | (247,20) | float64 | 帧、全场景 20 个位置状态分量 |
| /state/simulation/qvel | (247,19) | float64 | 帧、全场景 19 个速度自由度 |
| /state/simulation/ctrl | (247,8) | float64 | 帧、8 个执行器的输入 |
| /state/simulation/qacc_warmstart | (247,19) | float64 | 帧、19 个自由度的求解器加速度初始估计 |
| /state/simulation/qfrc_applied | (247,19) | float64 | 帧、19 个自由度的额外广义外力 |
| /state/simulation/xfrc_applied | (247,20,6) | float64 | 帧、刚体编号、外力 XYZ 和外力矩 XYZ |

## 两路 RGB

external 对应 MuJoCo 相机 agentview，是桌面斜俯视；wrist 对应 robot0_eye_in_hand，是固定在末端支架上的正面夹持视角。

```python
rgb = f['cameraColor/external'][i]       # (480,640,3)
pixel = f['cameraColor/external'][i,v,u] # (3,) = [R,G,B]
```

v 是图像行（0..479），u 是图像列（0..639）。原点位于图像左上，行向下，列向右。通道顺序为 RGB，每通道 0..255；使用 OpenCV 保存或显示时应注意转换成 BGR。

各 RGB 数据集属性：

| 属性 | 值与意义 |
| --- | --- |
| color_space | RGB |
| camera_name | agentview 或 robot0_eye_in_hand |
| axes | F,H,W,C，即帧、高、宽、通道 |

保存的是像素数组，不是视频编码字符串，不需要解码 MP4。

## 两路深度

每个像素保存到可见表面的光轴 Z 距离，单位米；float32，例如 0.107 表示 10.7 cm。它不是径向距离，不是 0..1 的 OpenGL 深度缓冲，也不是伪彩色图片。

```python
z_m = f['cameraDepth/wrist'][i,v,u] # 单个标量，单位米
valid = z_m > 0                    # 0 为无效背景
```

external/wrist 分别与同名 RGB 逐像素、同帧时间对齐。渲染 RGB 和深度期间不推进仿真。两路相机的相同像素坐标并不对应同一个世界点。

本文件有效深度范围（只统计 >0）：

| 相机 | 最小有效值 | 最大有效值 | 无效值 0 占比 |
| --- | ---: | ---: | ---: |
| external | 0.631668 m | 4.013449 m | 约 30.11% |
| wrist | 0.083709 m | 0.496146 m | 0% |

深度数据集属性：

| 属性 | 值与意义 |
| --- | --- |
| unit | m |
| depth_type | optical_axis_z |
| invalid_value | 0.0 |
| aligned_to | cameraColor/external 或 cameraColor/wrist |
| timestamp | image_timestamp |
| camera_name | agentview 或 robot0_eye_in_hand |
| axes | F,H,W |
| near_clip_m | 0.0199912144 m，MuJoCo 渲染近裁剪距离 |
| far_clip_m | 99.9560743 m，MuJoCo 渲染远裁剪距离 |
| source | MuJoCo metric depth rendering |

近远裁剪距离是渲染参数，不代表 D435i 的真实测量量程。数据为理想仿真深度，未模拟硬件最小测距、双目噪声或深度空洞。播放器的全局 0..2 m、腕部 0..0.5 m 只是颜色显示范围，不会裁剪文件中的数据。

## /eef_pose：每帧 7 维末端实测位姿

| 列索引 | 含义 | 单位 |
| --- | --- | --- |
| 0,1,2 | 世界坐标系 x,y,z | m |
| 3,4,5,6 | 四元数 qx,qy,qz,qw | 无量纲 |

参考点是模型 eef_site，位于 gripper_4c2_base_link 局部坐标 (0,0,0.143) m，即夹爪指尖工作点。不是腕部法兰中心，也不是红柱中心。姿态是该末端坐标系相对于世界坐标系的方向。

属性 columns='x,y,z,qx,qy,qz,qw'、position_unit='m'、frame='world'。

第 0 帧位置约为 (0.119498,0.000000368,1.013999) m，最后一帧位置约为 (0.169774,0.269902,0.908444) m。

## /joint：每帧 8 维实测关节角

| 列索引 | 关节名 | 含义 |
| --- | --- | --- |
| 0 | tl_robot_joint1 | 机械臂第 1 轴 |
| 1 | tl_robot_joint2 | 机械臂第 2 轴 |
| 2 | tl_robot_joint3 | 机械臂第 3 轴 |
| 3 | tl_robot_joint4 | 机械臂第 4 轴 |
| 4 | tl_robot_joint5 | 机械臂第 5 轴 |
| 5 | tl_robot_joint6 | 机械臂第 6 轴 |
| 6 | tl_robot_joint7 | 机械臂第 7 轴 |
| 7 | gripper_4c2_gripper_joint | 夹爪主动关节 |

全部为 rad。第 7 列不是夹爪宽度（米）或 0..1 闭合比例。此字段保存实际关节角，不是目标指令，也不包含夹爪所有从动关节。joint_names 属性保存上述名字的 JSON 数组。

已验证本文件中 joint 等于 qpos[:,:8] 转成 float32 的结果。

## 两种时间戳

- motion_timestamp[i]：第 i 帧机械状态的仿真时间，秒。
- image_timestamp[i]：第 i 帧两路 RGB 和两路深度的仿真时间，秒，与 motion_timestamp 逐项相等。

第 0 帧时间为 0，最后一帧约 12.30 s，相邻时间差约 0.05 s。第 i 个控制步的起止时间可直接读取 motion_timestamp[i:i+2]，不再独立保存 action_timestamp。浮点数中微小的末位差异属于表示误差。

## /skill_id：每帧阶段编号

| ID | 名称 | 观测帧索引（含首尾） | 数量 |
| --- | --- | --- | ---: |
| 0 | RESET，初始状态 | 0 | 1 |
| 1 | APPROACH，接近 | 1..30 | 30 |
| 2 | GRASP，抓取与试抬 | 31..91 | 61 |
| 3 | LIFT，抬升 | 92..116 | 25 |
| 4 | TRANSFER，搬运 | 117..191 | 75 |
| 5 | LOWER，下降 | 192..214 | 23 |
| 6 | RELEASE，释放与退回 | 215..246 | 32 |

names 属性是上述名称列表的 JSON 字符串。alignment='observation'，阶段编号与观测逐帧对齐。

## /state/simulation/qpos：完整 20 维位置状态

| 索引 | 内容 | 单位 |
| --- | --- | --- |
| 0..6 | tl_robot_joint1..7 | rad |
| 7 | gripper_4c2_gripper_joint | rad |
| 8 | gripper_4c2_r_3_joint | rad |
| 9 | gripper_4c2_l_1_joint | rad |
| 10 | gripper_4c2_l_3_joint | rad |
| 11 | gripper_4c2_r_2_joint | rad |
| 12 | gripper_4c2_l_2_joint | rad |
| 13,14,15 | 红柱世界位置 x,y,z | m |
| 16,17,18,19 | 红柱姿态 qw,qx,qy,qz | 无量纲 |

20 = 7 个机械臂位置 + 6 个夹爪位置 + 3 个红柱平移位置 + 4 个红柱四元数分量。

特别注意：这里红柱四元数是 MuJoCo 原生 WXYZ，eef_pose 为 XYZW；根属性 quaternion_order='xyzw' 对应导出的末端姿态约定，不能覆盖原生 qpos 的存储规则。

初始红柱位置为 (0.17,-0.27,0.8005) m，初始四元数为 (1,0,0,0) WXYZ。最后红柱位置约为 (0.169193,0.273592,0.799891) m。

## /state/simulation/qvel：完整 19 维速度状态

| 索引 | 内容 | 单位/坐标系 |
| --- | --- | --- |
| 0..6 | 机械臂七轴角速度，顺序同 qpos | rad/s |
| 7..12 | 六个夹爪关节角速度，顺序同 qpos | rad/s |
| 13,14,15 | 红柱线速度 vx,vy,vz | m/s，世界坐标系 |
| 16,17,18 | 红柱角速度 wx,wy,wz | rad/s，红柱局部坐标系 |

19 = 7+6+3+3。四元数需要 4 个数表示方向，但角速度只有 3 个独立分量，所以 qvel 比 qpos 少一维。不能把 qvel[16:19] 当作欧拉角变化率或四元数的逐项导数。

## /state/simulation/ctrl：8 维低层执行器输入

| 索引 | 执行器 | 内容与单位 |
| --- | --- | --- |
| 0..6 | torque_tl_robot_joint1..7 | 关节电机力矩输入，N·m；当前 gear=1 |
| 7 | gripper_4c2_drive | 夹爪位置执行器目标角，rad |

ctrl 保存采样时刻低层 8 个执行器的输入，用于恢复仿真状态。ctrl[7] 不是夹爪力矩；采样到的机械臂力矩不代表完整 400 Hz 力矩轨迹。

## /state/simulation/qacc_warmstart

每帧 19 个数，沿用 qvel 的自由度排列。用于给下一次约束求解提供加速度初始估计。旋转分量单位对应 rad/s²，平移分量对应 m/s²。

它是求解器辅助状态，不应当作经过专门采集、滤波或标定的机械臂加速度观测，不作为末端轨迹。

## /state/simulation/qfrc_applied

每帧 19 个数，沿用 qvel 的自由度排列。表示额外直接施加到自由度上的广义外力。旋转关节分量为 N·m；红柱平移分量为 N，其旋转分量为 N·m。

本文件所有数值均为 0。该字段不包含完整的电机力矩、重力或求解器接触力，不能据此认为“没有接触力”。

## /state/simulation/xfrc_applied

形状 (247,20,6)：
- 第 1 轴是帧。
- 第 2 轴是模型刚体 ID，不是 20 个关节。
- 第 3 轴为 [Fx,Fy,Fz,Tx,Ty,Tz]，世界坐标表达、施加在刚体质心的额外外力（N）和力矩（N·m）。

当前文件全部为 0；它不是接触力传感器，也不是每个接触点的法向力/摩擦力记录。

刚体 ID 映射：

| ID | 刚体名 |
| --- | --- |
| 0 | world |
| 1..8 | tl_robot_link0..7，按编号顺序对应 |
| 9 | realsense_mount |
| 10 | gripper_4c2_base_link |
| 11 | gripper_4c2_r_1 |
| 12 | gripper_4c2_r_3 |
| 13 | gripper_4c2_l_1 |
| 14 | gripper_4c2_l_3 |
| 15 | gripper_4c2_r_2_base |
| 16 | gripper_4c2_r_2 |
| 17 | gripper_4c2_l_2_base |
| 18 | gripper_4c2_l_2 |
| 19 | Can |

qpos 的第二轴和 xfrc_applied 的第二轴恰好都是 20，含义不同，不能按同一套索引读取。

## 文件属性：不是 Dataset，不增加时间轴

| 根属性 | 当前值/含义 |
| --- | --- |
| schema | autoarm_hdf5_episode_v2，格式版本 |
| robot | TCB710 |
| control_hz | 20 |
| frame_count | 247 |
| control_steps | 246 |
| complete | true，数据记录完整关闭 |
| success | true，任务成功 |
| status | success，运行结束状态 |
| episode_result | success，数据结果分类 |
| failure_reason | 空字符串 |
| recording_exception | 空字符串 |
| depth_recorded | true |
| timestamp_unit | simulation_seconds |
| quaternion_order | xyzw，导出的末端姿态约定；原生 qpos 仍按 MuJoCo 规则 |
| controller_law_version | tcb710_mass_scaled_velocity_servo_v1_grip_linear_v2_fast_guard1 |
| config_json | 用 JSON 字符串保存采集配置，见后文原始内容 |

state/simulation 组属性：
- format='mujoco_arrays'：逐数组保存 MuJoCo 状态。
- full_qpos_qvel_available=true：完整位置、速度状态可用。
- controller_reset_events_recorded=false：不再保存动作回放的控制器重置事件。
- model_signature：JSON 字符串，包括 nq=20、nv=19、na=0、nu=8、nbody=20、ngeom=40、nsite=3、nmocap=0，以及模型 XML 哈希。

其中 nq 是 qpos 的维数，nv 是速度自由度数，na 是额外执行器激活状态数（本模型为 0），nu 是执行器输入数，nbody 是刚体数（含 world）。模型签名用于回放前检查模型是否匹配，不是完整机器人模型文件。

## 配置字段如何理解

config_json 包含四个对象：
- simulation：机器人、控制器、碰撞和速度模式、相机模式、随机种子、采样频率、分辨率及运行限制。camera_width=640、camera_height=480 已显式指定，因此 camera_size=384 并不是本文件的实际分辨率。playback_rate=0 表示采集时不按实时速度等待，不改变仿真时间戳。
- recording：hdf5 模式、保存技能编号、物理状态及深度的开关。
- task：抓取放置任务、源/目标位置选项、六个阶段及目标位置容差。null 表示未显式指定，使用场景默认值。
- motion：运动比例、到位容差、抓取/抬升/搬运/退回间隙与 adaptive 抓取时序。距离值的单位为米；speed_scale 是无量纲比例。

## 数据用途与没有独立保存的内容

- State Replay：逐帧恢复 qpos、qvel 和辅助物理数组，再计算场景状态；不是用 eef_pose 反解整个机械臂。
- 本文件只保留末端四元数轨迹，使用 --mode state 回放。--mode actions 仅适用于含控制输入的历史 v1 文件。
- joint 和 eef_pose 适合作为训练观测；eef_pose 也作为回放误差参考。
- 没有单独保存接触力时间序列、关节加速度观测、末端速度、点云、相机内参 K、逐帧相机外参矩阵或机器人网格。红柱位姿可以从 qpos 读取。
- 相机几何和场景可由匹配的项目模型与 config 重建，但 HDF5 本身不是一个独立包含 CAD 的仿真工程。

## 存储方式

所有数据集使用 gzip 等级 1 无损压缩和 Fletcher32 数据块校验。RGB 每块一帧 (1,480,640,3)，深度每块一帧 (1,480,640)，其他数组沿时间轴每块 128 条。多字节数值类型开启 shuffle 字节重排，提高压缩效率；不改变数据数值。

没有另外保存 MP4、CSV、NPZ 或逐帧 PNG。数据可按帧读取，不必一次加载两路完整深度到内存。

## Python 读取示例

```python
import h5py
import json

with h5py.File('outputs/episode_003_rgbd.hdf5', 'r') as f:
    i = 100
    rgb = f['cameraColor/wrist'][i]        # (480,640,3), RGB
    depth = f['cameraDepth/wrist'][i]      # (480,640), m
    eef = f['eef_pose'][i]                # (7,), XYZ + XYZW
    joint = f['joint'][i]                 # (8,), rad
    interval = f['motion_timestamp'][i:i+2]  # (2,), s
    next_eef = f['eef_pose'][i+1]

    qpos = f['state/simulation/qpos'][i]
    can_xyz = qpos[13:16]                 # (3,), m
    can_quat_wxyz = qpos[16:20]           # (4,)
    config = json.loads(f.attrs['config_json'])
```

## config_json 原始内容


```json
{
  "simulation": {
    "env_name": "PickPlaceCan",
    "robot": "TCB710",
    "controller": "IK_POSE",
    "contact_profile": "elliptic5_noslip2",
    "gripper_collision_profile": "cad_hulls",
    "collision_guard": true,
    "arm_motion_profile": "fast",
    "wrist_camera_profile": "realsense_d435i_front",
    "external_camera_profile": "tabletop_overview",
    "seed": 20261020,
    "control_hz": 20,
    "camera_size": 384,
    "camera_width": 640,
    "camera_height": 480,
    "gui": false,
    "video": true,
    "max_control_steps": 3500,
    "max_wall_seconds": 600.0,
    "terminal_hold_frames": 0,
    "playback_rate": 0.0,
    "gui_hold_seconds": 3.0
  },
  "recording": {
    "mode": "hdf5",
    "save_skill_metadata": true,
    "save_physics_states": true,
    "save_depth": true
  },
  "task": {
    "type": "pick_place_can",
    "source_xy_world": null,
    "target_xy_world": null,
    "target_offset_xy": [
      0.0,
      0.0
    ],
    "eef_target_xyz": null,
    "waypoints_xyz": [],
    "commands": [],
    "skills": [
      "APPROACH",
      "GRASP",
      "LIFT",
      "TRANSFER",
      "LOWER",
      "RELEASE"
    ],
    "target_xy_tolerance_m": 0.06
  },
  "motion": {
    "speed_scale": 1.0,
    "pos_tol": 0.012,
    "pregrasp_clearance": 0.07,
    "lift_clearance": 0.12,
    "transfer_clearance": 0.08,
    "retreat_clearance": 0.08,
    "grasp_speed_profile": "adaptive"
  }
}
```
