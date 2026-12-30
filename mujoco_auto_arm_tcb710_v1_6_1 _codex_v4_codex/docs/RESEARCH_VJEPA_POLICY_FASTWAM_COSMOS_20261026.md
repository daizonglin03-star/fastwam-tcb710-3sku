# 面向 TCB710 数据生成项目的 V-JEPA Policy、Fast-WAM、Cosmos 调研

调研日期：2026-10-26。项目：`/home/yhn/Documents/dzl/code_git_wam/mujoco_auto_arm_tcb710_v1_6_1 _codex/`，当前软件版本 v1.6.8。

本文以公开论文、作者仓库的配置和数据加载代码，以及本项目当前源码与实际 HDF5 为依据。标为“官方”的数字是对应论文或配方；标为“建议”的数字是本项目实验起点，不是官方最低配置或性能保证。本次只增加调研文档，没有修改采集代码或已有数据。

## 1. 结论与版本纠正

本项目应该优先补齐**可用于策略训练的示教数据契约**：语言任务、动作标签及其物理含义、历史与未来采样、多样化场景、独立评测划分。双路 RGBD 和物理回放已经是较好的原始数据基础，不必为每个模型重做一次录制格式。

用户所指的是 **V-JEPA Policy: Building Effective World-Action Models on Predictive Visual Latents**，论文 `2609.37250`，本次读到的 HTML 为 **v2，2026-10-10**。[S1]

它使用 V-JEPA 2.1 作为冻结视觉编码器，并增加未来特征预测器与动作生成器。**V-JEPA 2.1 是视觉骨干，V-JEPA Policy 是后续完整策略方法**，不能用“介绍了 2.1”代替对 Policy 的调研。作者仓库为 `breez3young/VJEPA-Policy` 的 `release` 分支，并非 Meta 的 `facebookresearch/vjepa2` 仓库。[S2]

| 路线 | 本次核实的研究/版本 | 对数据生成项目的主要意义 |
| --- | --- | --- |
| V-JEPA Policy | 2026-09 论文、2026-10 v2 | 用视频、指令、状态与动作示教训练策略；可另外用无动作标签的视频预训练未来预测器 |
| Fast-WAM | 2026-03 论文；作者代码后续增加 Optional IDM、LeRobot 3.0 与推理优化 | 训练联合使用未来视频和动作；标准 Fast-WAM 推理跳过未来视频生成 |
| Faster-WAM | 2026-08 后续研究 | 保留推理时的未来特征条件，强调分布外鲁棒性；适合加入相同数据上的对照实验 |
| Cosmos 3 | 2026-05 发布；2026-07 Edge；2026-10 Simulation 示例 | 用于动作条件视频预测、策略、视觉迁移与交互仿真；不同 checkpoint 的数据契约不同 |
| Cosmos-Predict2.5 | 前代、较成熟的 2B 机器人动作条件配方 | 算力较紧时可做视频预测对照，不应称为最新 Cosmos |

**建议顺序：先完善原始示教数据与 HDF5 训练适配器 → V-JEPA Policy 基线 → Fast-WAM/Faster-WAM 对照 → Cosmos 的动作预测或视觉迁移扩展。** 不建议把三个大模型都装进采集程序，也不需要在生成每条数据时运行这些模型。

## 2. V-JEPA Policy：算法、配置与输入

### 2.1 算法到底做什么

冻结的 V-JEPA 2.1 视觉编码器提取观测和训练期未来图像的特征；冻结的 T5-XXL 编码任务指令。可训练的未来预测器接收已观测图像特征、指令和当前本体状态，预测未来视觉特征。动作专家复用预测器的 context K/V，再通过 flow matching 生成动作块。[S1–S4]

模型在推理期仍计算未来相关特征，但不需要像视频生成器那样迭代生成未来像素。未来真实图像只提供训练监督，部署时不能作为输入。

论文报告主模型约 **0.9B 参数，其中约 0.6B 可训练**。T5 文本模型的离线缓存成本应单独考虑，不能据此把整套 T5 在线部署也算进 0.9B。[S1]

两种训练路线：

1. **From Scratch**：视觉与文本编码器使用预训练权重并保持冻结；未来预测器与动作专家从随机初始化联合学习。“从头训练”指这两个模块，不是从头训练 V-JEPA 骨干。
2. **Pretrained Predictor**：先用 DROID 的视频、指令和本体状态预训练未来预测器，不使用动作标签；再迁移预测器，随机初始化动作专家，进行下游联合训练。

论文报告 From Scratch / Pretrained Predictor 的 LIBERO 成功率为 97.25% / 98.70%，LIBERO-Plus 为 79.25% / 91.50%。这些是特定基准结果，不代表 TCB710 上的预期成功率。[S1,S2]

**权重发布状态：截至本次读取，作者 README 中 LIBERO 策略、RoboCasa-GR1 策略、DROID 预训练未来预测器均仍为未勾选的发布计划。代码与配方公开，但不能按“已有完整官方策略权重可直接下载”安排实施。** Meta 的 V-JEPA 2.1 视觉骨干权重已公开。[S2,S5]

### 2.2 官方参考配置

以下为作者 LIBERO 配方，不是本项目已有配置项。[S3,S4]

| 项目 | 官方参考值 |
| --- | --- |
| 视觉骨干 | 冻结 V-JEPA 2.1 ViT-L，约 300M；registry ID `vjepa2_1_vitl` |
| 骨干 checkpoint key | `ema_encoder`，需与所下载文件核对 |
| 文本 | 冻结 `google/t5-v1_1-xxl`，缓存特征宽度 4096、长度 128 |
| 相机 | 两路，**分别编码**，`view_layout=independent` |
| 模型图像尺寸 | 每路 224×224；原始录制可继续保留 640×480 |
| 视觉 patch / tubelet | 16 / 2 |
| 原始动作窗口 | `num_frames=33`，32 条动作 |
| 历史范围与视觉采样 | `past_frames=4`，`video_frame_stride=4` |
| 实际 RGB 采样偏移 | `[-4,0,4,8,12,16,20,24,28,32]`，每路 10 帧 |
| context | 前 1 个 tubelet，即 2 帧观测；其余作为未来目标 |
| future predictor | 24 层，hidden 1024，16 个 attention heads |
| action expert | 24 层，hidden 512，condition heads 8 |
| 动作 | LIBERO 为 7 维，chunk 32；本项目可自定义维数 |
| 本体状态 | LIBERO 原生 8 维；固定打包上限 48 维 |
| 状态打包 | 归一化后的值补齐 48 维，再拼接 48 维 validity mask，共 96 维；不表示需要采集 48 个关节 |
| 优化 | AdamW，lr 1e-4，weight decay 0.01，BF16，未来/动作损失权重均为 1 |
| 联合训练参考 | 8 GPU × 每卡 batch 16 × accumulation 1 = 全局 128；21,360 updates |
| 预测器预训练参考 | 8 GPU × 每卡 batch 24 = 全局 192；100,000 updates；DROID 文本缓存长度 129 |
| 动作推理 | 10 个 flow steps |

在本项目 **20 Hz** 下，上述偏移对应：过去 0.2 秒与当前图像作为 context，未来每 0.2 秒一帧，覆盖至未来 1.6 秒；动作则保留每 0.05 秒一条。不能把 10 帧输入误读成“原始相机改成 10 FPS”。

### 2.3 本项目应该交付的训练样本

自定义适配器的官方接口为 `--dataset-factory package.module:build_dataset`，因此可以直接读取本项目 HDF5，无需先转成视频再解码。[S6]

```text
video:         [2, 3, 10, 224, 224]    # external、wrist，固定相机顺序
context:       [128, 4096]            # T5 缓存
context_mask:  [128]                  # 有效文本 token
proprio:       [D_state]              # 当前 t 的状态，适配器定义具体语义
action:        [32, D_action]         # t..t+31 的训练标签
action_is_pad: [32]                   # 动作 padding mask
```

`proprio` 可以采用当前已有的 `joint[8]`，也可以采用末端位姿加夹爪状态，或者组合状态；必须设置对应 `proprio_dim` 并固定单位、顺序和归一化。**同样是 8 维，不代表本项目的“七轴关节角+夹爪角”和 LIBERO 的 8 维状态具有相同语义。**

无动作标签的 predictor-only 阶段只需视频、语言和状态；当前数据补上语言与采样适配即可进入这一路线。联合策略训练还需要定义可靠的动作监督。

训练期的未来 context masking 必须交给正确的模型/采样契约，禁止把完整未来特征直接提供给部署时不存在的 context 路径。训练统计只用 train 集计算。

## 3. Fast-WAM 与 Faster-WAM

### 3.1 算法及其区别

Fast-WAM 使用 Wan2.2-TI2V-5B 的视频骨干、VAE 和文本组件，再加入约 1B 的动作专家，论文给出的主模型总规模约 6B。训练通过未来视频与动作联合监督学习；标准 first-frame 推理从当前图像、语言和本体状态直接预测动作，不生成未来视频。[S7,S8]

作者后续代码增加了 **Optional IDM**：同一个训练后的模型可以选择 `idm` 或 `first_frame` 推理模式。这是目前作者实现中的功能，不能把标准 Fast-WAM 描述为“永远没有未来建模”。

Faster-WAM 是另一篇后续工作。它保留未来条件，通过稀疏交互和 K/V 复用减少成本，论文特别强调分布外泛化。其 LIBERO-Plus 对照报告 Fast-WAM 49.14%、Faster-WAM 73.57%，但这些结果属于 Faster-WAM 自己的实验设置，不能与 V-JEPA Policy 论文里的 Fast-WAM 数字直接拼成统一排行榜。[S9]

对本项目而言，应该采集能支持共同对照的数据：相同任务和动作标签，固定分布内划分，再增加位置、光照、物体和相机变化的独立测试集。无需为 Fast-WAM 与 Faster-WAM 使用不同原始录制协议。

### 3.2 官方参考输入与配置

| 项目 | Fast-WAM 作者当前 LIBERO 配方 |
| --- | --- |
| 骨干 | `Wan-AI/Wan2.2-TI2V-5B`；约 1B action expert |
| 训练数据 | LeRobot 2.1 或 3.0；也可另写本项目适配器 |
| 相机 | external + wrist，两路各 resize 224×224 后横向拼为 **224×448** |
| 动作窗口 | 32 条动作，连续 33 个状态时刻 |
| 视频采样 | 偏移 `[0,4,8,12,16,20,24,28,32]`，共 9 帧；`action_video_freq_ratio=4` |
| action / state | LIBERO 参考 7 / 8 维；维数由 data/processor 配置决定 |
| 语言 | T5，最大长度 128；可预缓存，或按作者新实现在线编码 |
| 动作归一化 | 参考配置 min/max，数据统计需与训练集匹配 |
| 训练 | lr 1e-4，weight decay 0.01，BF16；LIBERO task batch 16、10 epochs |
| 推理 | 10 denoising steps，CFG=1；评测 `replan_steps=10` |
| 动作 scheduler shift | 当前默认 1.0；原始发布权重复现实验应按 README 设置 5.0 |
| 推理优化 | `compile_action_infer=true`；不同模式/权重应保持配方匹配 |

V-JEPA Policy 的两路相机独立编码，Fast-WAM 则在这个配方中拼成一张图。二者的预处理应该由各自 adapter 完成，原始 HDF5 均保留原分辨率与两路分离的数据。

Fast-WAM 推理所需：当前两路 RGB、任务语言、当前本体状态。训练还需要未来视频和动作块。它的“推理不用未来视频”不意味着“采集可以不录完整轨迹”。

## 4. Cosmos：应按任务选择数据契约

### 4.1 当前最新版本

NVIDIA 当前主系列为 **Cosmos 3**：Edge 4B、Nano 16B、Super 64B。架构统一了 reasoning 与 generation，可用于文本/视觉推理、视频预测、动作和策略。2026-10 还增加了 Simulation 示例。Predict2.5 仓库已明确把后续研发引导至 Cosmos 3。[S10,S11]

不能把“Cosmos”视为一个固定输入输出的机械臂算法：

| 任务/模型 | 输入 | 输出 | 本项目最相关的缺项 |
| --- | --- | --- | --- |
| Cosmos 3 forward dynamics | 初始 RGB/观测、未来动作轨迹，按 recipe 提供文本/域信息 | 未来视频 | 动作契约、归一化、相机布局和对应 embodiment adapter |
| Cosmos 3 action policy | 观测、任务指令、本体状态 | 动作，可同时有未来视频 | 可执行动作标签、语言、状态字段映射 |
| Cosmos 3 transfer | 文本 + 深度/分割/边缘等控制视频 | 与控制几何对应的视觉视频 | 文本、控制图规范、几何一致性与标签审查 |
| Cosmos 3 reasoner | 图像/视频 + 问题或指令 | 文本判断/解释 | 相应任务提示词和人工/仿真真值，不输出底层力矩控制 |
| Cosmos3-Nano-Sim-Bimanual | 初始图像、逐帧动作和相机运动，文本可选 | 自回归视频 | 官方示例面向 AgiBot/YAM；TCB710 为新 embodiment |

已有双路深度适合支持 transfer 的控制信号实验，但深度不是所有策略模型的必需输入，也不能把“增加深度”当成“已经具备策略示教”。

### 4.2 不能混用的动作规格

**Cosmos 3 DROID 前向动力学**配方使用 `ee_pose`，10 维：平移增量 3 + 连续旋转表示 rot6d 6 + 夹爪 1；chunk 16。官方动作概览里 DROID 示例为 15 FPS，UMI 示例为 20 FPS。[S12,S13]

**Cosmos 3 DROID 策略**训练配方则明确使用 `joint_pos`：**8 维绝对关节目标，包含夹爪**，使用本体状态，chunk 32（33 个时刻），LeRobot 3.0。[S14]

**Cosmos 3 LIBERO 策略**配方又使用 10 维 `frame_wise_relative` 末端动作；两路 256×256 视角拼接为 256×512，再按模型 canvas 规则处理。[S15]

**Cosmos 3 Sim-Bimanual** 还存在 59 维统一语义映射、补到 64 维并带有效位掩码的契约，使用 chunk anchor。它不是“任意一条 10 维动作直接补零就可以使用”的接口。[S16]

因此，本项目应先保留可追溯的原生状态和命令，再通过版本化 adapter 导出某个具体 recipe 要求的数据。不能给所有 Cosmos 模型统一套用 `action=[dx,dy,dz,droll,dpitch,dyaw,gripper]`。

若选择较小的 **Cosmos-Predict2.5 2B robot/action-cond** 作为对照，其 Bridge 配方使用初始图像、12 条动作/13 帧视频，末端位置和 Euler 姿态、夹爪字段，示例模型分辨率 256×320。官方还提供 DMD2 动作条件蒸馏。它与 Cosmos 3 的 rot6d/joint_pos 契约不同。[S17]

### 4.3 时间与相机要求

本项目 20 Hz 可自然适配使用 20 FPS 的 recipe。针对 15 FPS 或 30 FPS 的 recipe，应使用有记录的时间戳重采样，或者按支持的接口重新配置/训练，不能只把文件 FPS 标签改成 15/30。

重采样时应从绝对位姿计算新时间间隔上的动作：位置插值、姿态 SLERP、离散开闭命令按其约定保持；旋转增量通过旋转组合计算。不要线性插值四元数后不归一化，也不要简单相加 Euler 增量。

相机数由具体数据集/checkpoint 决定。DROID 常有外部左右视角及腕部；TCB710 目前只有 external 与 wrist，应该明确选定两视角 recipe/自定义 adapter。缺少的第三视角不能用重复帧冒充。

## 5. 硬件与软件配置：官方事实和本机建议分开看

### 5.1 本机只读检查

| 资源 | 本次检测值 |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5090，32,607 MiB 总显存，compute capability 12.0 |
| 驱动 | 595.84 |
| CPU | 32 个逻辑 CPU |
| 内存 | 总计约 60 GiB；检测时可用约 26 GiB，随其他任务变化 |
| 项目所在文件系统 | 总计约 1.8 TiB，可用约 1.1 TiB |
| 本次工具调用的 Python/Torch | Python 3.13.12；Torch 2.11.0+cu130；CUDA available=True |

这里的 Python 是本次执行命令的解释器，不能替代用户已有采集环境的版本锁定；`REVIEW_USER_CHANGES_20261026.md` 另记录过 Python 3.10 的采集环境。总显存不等于当前空闲显存，本次没有加载模型或启动训练。

### 5.2 资源预算

| 路线 | 可以确认的官方事实 | 对本机的建议 |
| --- | --- | --- |
| V-JEPA Policy 推理 | 论文在 RTX 4090、三视角、batch 1 下报告动作核心平均 178.17 ms，PyTorch allocated 峰值 4.66 GiB | 5090 32GB 具备尝试条件；需要先有匹配策略权重，且加上图像 I/O、预处理、反归一化与执行延迟 |
| V-JEPA Policy 训练 | 参考下游配方 8 卡、全局 batch 128；官方 setup 明确未给实测最低显存保证 | 先双视角224、BF16、microbatch1、梯度累积和 activation checkpointing 做短跑；峰值实测后再定 batch |
| Fast-WAM 推理 | 原论文延迟测试机器是 RTX 5090D V2 32GB；作者后续 README 另报告 RTX4090 约110ms、H20约210ms 的优化路径 | 本机与论文显存档位接近，可尝试；不能把不同版本/硬件/计时范围的数字当成本机实测 |
| Fast-WAM 完整训练 | 作者说明 LIBERO 8 GPU；RoboTwin 为加速使用64 GPU | 6B 联合训练不适合按单卡推理显存预算估算；先做数据通路和小 batch 可行性测试，正式预算另测 |
| Cosmos3-Edge 4B | 官方面向较小设备；具体生成/策略能力由 checkpoint 与 backend 决定 | 优先选择这个规模做本地可行性测试，不能把 Nano 示例改个名字就视为已兼容 |
| Cosmos3-Nano 16B | BF16 仅16B主权重就约32GB十进制，另有激活、VAE等 | 32GB 显卡不应按全模型常驻标准配置安排；需评估量化/卸载或更大显存设备 |
| Cosmos3-Super 64B | 官方目标硬件为 H200/B200/GB200 等 | 本机不作为标准完整部署目标 |

“模型178ms/110ms”都不等于逐控制周期20Hz推理；本项目20Hz每步只有50ms。训练保留20Hz动作，部署通常使用动作块、较低频重规划和持续运行的底层控制器；这部分是后续策略接入工作，不是要求生成数据时降低控制频率。

V-JEPA Policy 的 4.66GiB 是论文规定的动作核心测试峰值，不能当成训练显存或所有端到端模式的最低显存。[S1]

### 5.3 独立环境

| 环境 | 关键依赖/注意点 |
| --- | --- |
| 现有采集环境 | 按本项目锁定 MuJoCo、NumPy、h5py；`requirements_tcb710.txt` 规定 NumPy <2 |
| V-JEPA Policy | Python≥3.10，Torch≥2.2 等；使用作者项目独立环境并记录完整 lock；参考可选 LIBERO 依赖不是 TCB710 的强制依赖 |
| Fast-WAM | 作者配方 Python3.10，Torch2.7.1+cu128、torchvision0.22.1+cu128；pyproject 锁定 NumPy2.2.6 等 |
| Cosmos Framework | Python≥3.10，CUDA≥12.8；当前推荐 CUDA13 环境，按框架 lock/container 匹配 attention 与视频解码库 |

Fast-WAM 的 NumPy2.2.6 与现有采集项目 NumPy<2 **直接冲突**。建议采集与学习模型通过 HDF5/adapter 或后续独立推理服务协作。不要为了安装策略包直接升级已经验证的采集环境。[S8,S18]

本机支持 Blackwell，需使用支持 sm_120 的 Torch/CUDA/attention 组合。检测到当前 Torch 可初始化 CUDA，并不表示它与所有上游锁定依赖都兼容。

## 6. 本项目现状：按当前 HDF5 v2 核查

主要依据：`autoarm/hdf5_episode.py`、`autoarm/executor.py`、`autoarm/tcb710_env.py`、`scripts/collect_batch.py`、`scripts/build_temporal_index.py`、`README_HDF5.md` 与实际 `outputs/episode_003_rgbd.hdf5`。

### 6.1 已有的数据

| 当前字段/能力 | 实测/源码事实 | 可用于什么 |
| --- | --- | --- |
| `cameraColor/external`、`cameraColor/wrist` | 各 `[247,480,640,3]` uint8 RGB | 三条路线的视觉输入与未来监督 |
| 两路 `cameraDepth` | `[247,480,640]` float32，米制光轴Z深度，0无效，与RGB对齐 | 视觉迁移、几何监督、辅助评估 |
| `eef_pose` | `[247,7]`，世界坐标XYZ+XYZW四元数，实测值 | 末端状态、派生轨迹标签 |
| `joint` | `[247,8]`，七轴角度+4C2主动关节实测角，单位rad | 当前本体状态、派生关节轨迹标签 |
| 两类时间戳 | 0..12.30s，间隔约0.05s，图像/运动对齐 | 历史/未来窗口与动作对齐 |
| `skill_id` | 可选，RESET及六阶段 | 辅助分段；不能代替完整语言任务 |
| `state/simulation/*` | qpos、qvel、ctrl、求解器/外力状态 | 状态恢复、诊断、仿真真值评估 |
| 根属性 | complete/success/status/config_json/controller版本等 | 质量筛选与重现基础 |
| 批量扰动 | 已有 source/target XY jitter | 初步位置变化；尚不能替代多样化数据集 |

样例有246个控制步、247个观测。采样密度本身足够构造 V-JEPA Policy 和 Fast-WAM 的参考窗口。

### 6.2 当前最关键的限制

1. **HDF5 v2 已移除原始 `action`、`action_timestamp` 与控制器重置事件。** `record(..., action=...)` 仍接收输入，但当前实现没有写入动作。`read_episode()` 对 v2 出现这些旧根字段会主动报错，不能直接往旧 v2 文件塞回 `action`。
2. `eef_pose` 是实测状态，不是发给控制器的目标。`state/simulation/ctrl` 的前7维是采样时刻的关节力矩，最后1维是夹爪位置执行器目标；它不是原生7维笛卡尔 Action，也不是完整400Hz力矩轨迹。
3. `joint[:,7]` 是4C2主动转轴角，不是夹爪宽度或0..1开度。本次样例该角约0..0.229rad；名义驱动范围0..0.865rad。夹物时实际关节角不能代表原始闭合目标或夹持预紧量。
4. 没有显式语言指令、language/task索引及模型训练标签契约。`task.type=pick_place_can` 与 skill编号不足以覆盖语言条件策略的任务表达。
5. 没有独立存储相机K矩阵及标准化外参。部分参数可由保存配置和模型重建获得，但目前不是数据集的显式标定契约。
6. 时序索引、旧数据审计与部分导出工具仍依赖 `capture_manifest.json`、PNG/NPZ的旧目录，不能直接用于当前单文件HDF5；应保留复用思路，补读HDF5的实现。
7. outputs 中现有3份文件主要是录制/视角升级样例，不能据此当作3个独立任务分布的训练、验证、测试集。

### 6.3 没有原始动作，是否完全不能用？

不是。必须区分三种研究用途与标签：

| 标签/用途 | 当前v2是否可用 | 额外工作与限制 |
| --- | --- | --- |
| V-JEPA Policy predictor-only | 基本可以 | 补指令、状态归一化、正确历史/未来采样；不要求动作标签 |
| 旧V-JEPA 2-AC的实测位姿增量 | 可以派生 | 官方本来就从实测末端轨迹计算增量；需夹爪映射、坐标、旋转与时间尺度一致 |
| 轨迹跟踪策略的下一位姿/下一关节位置标签 | 可以派生 | 明确命名为实测轨迹目标，后续配套跟踪控制器；不能声称恢复了原始命令 |
| 模仿当前 `TCB710Env.step()` 原生7维命令 | 不能可靠完整恢复 | 新采集应显式记录传入命令、执行时间区间、控制契约和必要控制器参考状态 |

尤其是抓取：实测夹爪角受到物体接触限制，闭合命令却可能继续增加以建立力。仅把下一帧实测夹爪角作为闭合目标，会改变预紧效果。这是优先记录原始夹爪命令的实际理由。

## 7. 应补充的字段与动作契约

### 7.1 建议最小补充集合

保留“一条任务一个HDF5”的原始数据习惯。以下为**未来数据格式设计建议**，不是已经支持的配置或字段；现有v2文件保持不变。

| 优先级 | 建议补充 | 具体用途 |
| --- | --- | --- |
| P0 | `task_id`、`language_instruction`、语言版本 | 条件策略和预测器训练；描述目标物体、目标区域、操作与约束 |
| P0 | 原生 `action_command[N,7]` 与 `action_time_interval[N,2]`，或选定的其他动作监督 | 支持可执行策略示教；保存每条动作的起止时刻与前后观测对应 |
| P0 | `action_spec`：名称、单位、坐标系、旋转表示、delta/absolute、scale、夹爪方向 | 防止同维不同义；确保模型输出能被相应控制器解释 |
| P0 | 机器人/夹爪/控制器版本、资产hash、原始episode身份 | 可重复与去重；也用于不同相机版本间防泄漏划分 |
| P0 | HDF5历史/未来窗口索引及padding mask | V-JEPA Policy 10帧/32动作与Fast-WAM 9帧/32动作 |
| P0 | 按episode与场景族分组的split | 同轨迹裁剪、不同相机、重复采集不能跨集合 |
| P1 | `gripper_width_m`或经标定的开度、命令目标角 | 不把转轴角冒充米制宽度；区分实测与命令 |
| P1 | 相机K、图像方向、`T_base_camera`、`T_eef_camera`及标定版本 | 几何、视角变换、手眼标定、sim-to-real |
| P1 | 物体/场景随机化参数、task目标、实际初始状态、随机种子 | 形成可解释的训练分布和分布外测试 |
| P1 | 成功/失败/截断、terminal与timeout原因、关键事件时间 | 避免把超时或损坏当普通失败；筛选示教与世界模型数据 |
| P2 | 物体真值位姿、目标距离、双指接触/法向力、碰撞标签 | 物理一致性与任务评估；默认只供评估，不给部署策略泄漏仿真真值 |
| P2 | segmentation、edge等控制图 | Cosmos视觉迁移与几何一致性研究 |

语言可先用可核对的模板，例如“将取物区的红色圆柱抓起并放到目标区”。随着物体与目标增加，记录明确对象ID、目标ID及语言描述。若使用T5参考配方，可优先保留统一英文指令及中文对照；同义改写只能改变语言，不能伪装成新的物理示教。

### 7.2 本项目原生Action不能直接改名成米制增量

当前 `TCB710Env.step()` 接收 `[-1,1]` 的7维输入：

```text
[u_x, u_y, u_z, u_Rx, u_Ry, u_Rz, u_gripper]
```

代码中平移参考目标更新为 `reference_target_pos += 0.3 * u_xyz`；旋转为世界坐标左乘的轴角增量，模长乘0.12；夹爪将[-1,+1]映射到[0,0.865]rad，其中-1开、+1闭。这里的平移更新围绕控制器累计参考目标，不等于每步实测末端位移。[L2]

因此要区分：

```text
action_command      原始归一化控制器输入
action_eef_achieved  由实测轨迹计算的末端运动
action_joint_target  选定关节位置跟踪接口的目标
```

新数据可同时记录原始命令与实测状态，按模型适配器导出其中一种标签。若只保留现有v2，可以先做“派生实测轨迹目标”的研究，但应记录 `action_source=derived_measured_state`，不能将其无条件传入原生 `env.step()`。

### 7.3 位姿、夹爪、相机转换规则

末端统一保留XYZW四元数母数据，在各adapter内转换为指定旋转表示。世界坐标的旋转差可定义为 `R_next @ R_current.T`，末端局部差则为 `R_current.T @ R_next`；两者必须明确区分。Cosmos rot6d还要遵守其实现使用的列/行顺序与锚点。

`q`与`-q`表示同一旋转，建立时间序列时先做符号连续化；不要把四元数分量差当成旋转增量。`state/simulation/qpos`里物体四元数沿用MuJoCo的WXYZ，不能套用`eef_pose`的XYZW规则。

4C2为联动转动夹爪。若需要物理开口宽度，应从夹指几何或标定曲线得到，不宜假定“主动转轴角与开口宽度严格线性”。即便使用0..1 actuator开度，也必须与`width_m`区分。

相机从MuJoCo/OpenGL约定转换到OpenCV约定时要处理轴向；腕部相机的世界外参随机器人运动变化。图像resize/crop改变K，深度与RGB必须使用同一几何变换，深度插值要保留无效mask。

## 8. 数据多样性与容量

当前任务主要是固定红柱的脚本取放，改变seed不自动产生不同任务或不同物体。批采脚本已支持源点与目标点XY扰动，但还需要按实验逐步增加：物体类型/颜色/尺寸、目标区域、初始姿态、背景/光照、相机小扰动、遮挡、摩擦/质量、轨迹速度和扰动恢复。

采集前先验证采样范围可达且任务定义一致。不要把不可达目标、CAD碰撞或录制崩溃混成“困难示教”。成功示教用于首轮动作模仿；失败、滑移、碰撞和恢复样例保留单独标签，用于预测、风险与恢复实验。只有成功数据会限制模型对失败状态的覆盖，但直接模仿失败动作同样不合理。

**建议规模，非论文最低要求：** 先100–300条有变化的episode验证数据/训练闭环；随后按任务扩到1000–5000条，依验证曲线决定是否继续。若加入多个物体和任务，应按任务/场景分布分配数量，而非只追总条数。

不要只随机切窗口。优先按原始episode身份与场景族划分，例如train/validation/test=80/10/10，再额外建立未见物体、位置范围、光照、相机与物理参数测试集。同一物理轨迹的视角升级样例和重新编码副本应属于同一组。所有归一化统计由train集生成并冻结。

对当前247帧样例：

| 样本定义 | 不跨episode且不补历史/未来的候选数 |
| --- | ---: |
| V-JEPA Policy，过去4步+未来32步 | 211 |
| Fast-WAM，当前到未来32步 | 215 |

这些窗口高度重叠，不能算作211或215条独立示教。

当前RGBD样例实际文件大小 **158.505MB**、时长12.30秒。按这个特定场景的压缩率估算：

| 数据量 | 估算体积 |
| --- | ---: |
| 1小时 | 约46.4GB |
| 1000条同等长度episode | 约158.5GB |
| 10000条同等长度episode | 约1.585TB |

压缩率受背景、深度噪声和场景变化影响。未压缩双路RGB+float32深度在640×480、20Hz下约86MB/s、310GB/h。训练时按需读RGB，不要为每个窗口加载整条深度和物理trace；h5py文件应由各DataLoader worker单独打开。可以另建可重建的训练缓存，原始采集仍保持每episode一个HDF5。

## 9. 对这个数据生成项目的实施清单

以下为建议工作，**尚未实现**。

| 顺序 | 涉及文件/新增模块建议 | 完成标准 |
| --- | --- | --- |
| 1 | 数据协议文档；`autoarm/hdf5_episode.py`、`config.py` | 明确动作源、单位、语言、时间对齐；如新增训练录制格式则使用新schema/显式模式，兼容当前v2 |
| 2 | `autoarm/executor.py`、`tcb710_env.py`中的采集钩子 | 一条命令对应`obs[t]→obs[t+1]`；记录原始命令和必要参考状态；夹爪命令与实测分开 |
| 3 | 新增HDF5读取与窗口索引，例如`autoarm/datasets/`、`scripts/build_hdf5_temporal_index.py` | 不跨episode，支持V-JEPA Policy的历史帧与两种未来窗口；padding显式标记 |
| 4 | 新增V-JEPA Policy `dataset-factory` adapter | 正确返回video/context/proprio/action/mask；相机顺序和预处理可复现 |
| 5 | 语言缓存与统计，例如`scripts/prepare_training_metadata.py` | 同一任务与模板得到一致缓存；统计只读train；产物带版本与hash |
| 6 | 扩展`collect_batch.py`和场景配置 | 任务、物体、源/目标、视觉/物理随机化可重现；输出实际采样值 |
| 7 | 扩展`validate_episode.py`及HDF5数据审计 | 检查时间、动作长度、夹爪单位、旋转有效性、无跨split重复、类别数量与失败原因 |
| 8 | 增加Fast-WAM/Cosmos adapter或LeRobot导出 | 同一母数据转换后能通过各模型shape与归一化检查；不能只改字段名 |
| 9 | 独立评测/未来推理接入 | 固定测试场景；成功率、滑移、碰撞、任务时长、延迟与峰值显存；模型输出按明确定义执行 |

先做第1–5项，可把当前采集器变成可用于V-JEPA Policy研究的数据源。第6–7项决定实验是否具有泛化意义。第8项之后再开展多模型对照，避免维护多个不一致的原始数据集。

CAD支架与外壳干涉、真实D435i手眼标定和噪声建模属于已有工程限制：纯仿真首轮训练可以明确标注这些条件；开展sim-to-real前，应按现有核查报告解决装配与标定问题。它们不要求马上给模型增加点云、触觉或力矩输入。[L3]

## 10. 来源与可复查位置

**V-JEPA Policy**

- [S1] 论文：https://arxiv.org/abs/2609.37250 ；本次HTML：https://arxiv.org/html/2609.37250 ，v2，2026-10-10；重点第3节、附录A.2与F。
- [S2] 作者代码与权重发布计划：https://github.com/breez3young/VJEPA-Policy/tree/release
- [S3] 官方训练说明：https://github.com/breez3young/VJEPA-Policy/blob/release/docs/training.md
- [S4] 官方LIBERO启动参数：https://github.com/breez3young/VJEPA-Policy/blob/release/scripts/train_vjepa_policy.sh
- [S5] Meta视觉骨干与V-JEPA 2-AC：https://github.com/facebookresearch/vjepa2 ；2.1论文：https://arxiv.org/abs/2603.14482
- [S6] 自定义数据契约：https://github.com/breez3young/VJEPA-Policy/blob/release/docs/extensions.md ；时序采样：https://github.com/breez3young/VJEPA-Policy/blob/release/src/vjepa_policy/datasets/lerobot_video.py ；资源限制说明：https://github.com/breez3young/VJEPA-Policy/blob/release/docs/setup.md

**Fast-WAM / Faster-WAM**

- [S7] Fast-WAM论文：https://arxiv.org/abs/2603.16666
- [S8] 作者仓库：https://github.com/yuantianyuan01/FastWAM ；数据配置：https://github.com/yuantianyuan01/FastWAM/blob/main/configs/data/libero_2cam.yaml ；模型配置：https://github.com/yuantianyuan01/FastWAM/blob/main/configs/model/fastwam.yaml ；软件依赖：https://github.com/yuantianyuan01/FastWAM/blob/main/pyproject.toml
- [S9] Faster-WAM论文：https://arxiv.org/abs/2608.04404 ；代码：https://github.com/hustvl/FasterWAM

**Cosmos**

- [S10] Cosmos 3主仓库与发布时间：https://github.com/NVIDIA/Cosmos
- [S11] 模型、输入输出与Simulation规格：https://github.com/NVIDIA/Cosmos/blob/main/docs/reference/models.md
- [S12] 动作模式与动作定义：https://github.com/NVIDIA/cosmos-framework/blob/main/.agents/skills/cookbooks/cosmos3/generator/action/README.md
- [S13] DROID前向动力学配方：https://github.com/NVIDIA/cosmos-framework/blob/main/docs/action_fd_droid_posttrain.md
- [S14] DROID策略配方：https://github.com/NVIDIA/cosmos-framework/blob/main/docs/action_policy_droid_posttrain.md
- [S15] LIBERO策略配方：https://github.com/NVIDIA/cosmos-framework/blob/main/docs/action_policy_libero_posttrain.md
- [S16] Sim-Bimanual独立动作规格：https://github.com/NVIDIA/cosmos-framework/blob/main/.agents/skills/cosmos3-nano-sim-bimanual/post-training/references/unified-v1-action-schema.md
- [S17] Predict2.5动作条件训练：https://github.com/nvidia-cosmos/cosmos-predict2.5/blob/main/docs/post-training_video2world_action.md
- [S18] Cosmos Framework环境：https://github.com/NVIDIA/cosmos-framework/blob/main/docs/setup.md ；模型推理基准：https://github.com/NVIDIA/Cosmos/blob/main/docs/reference/inference_benchmarks.md

**本项目证据**

- [L1] [单文件HDF5说明](../README_HDF5.md)、[录制实现](../autoarm/hdf5_episode.py)、[实际RGBD字段说明](../EPISODE_003_RGBD_FIELDS.md)。本次直接读取了样例的dataset形状、dtype、根属性、时间和文件大小。
- [L2] [动作解释与控制实现](../autoarm/tcb710_env.py)、[逐步记录入口](../autoarm/executor.py)、[4C2参数](../autoarm/gripper_4c2.py)。
- [L3] [现有工程核查与限制](../REVIEW_USER_CHANGES_20261026.md)。该文档顶部已说明动作字段移除，下方部分动作回放结果属于历史记录。
- [L4] [旧时序索引](../scripts/build_temporal_index.py)、[批采脚本](../scripts/collect_batch.py)、[项目依赖](../requirements_tcb710.txt)。

本次核对的上游revision，便于复现上述结论：

| 仓库/分支 | revision |
| --- | --- |
| VJEPA-Policy / release | `d0e75c44463f85942f3580813fbcfe904cc0cf15`，2026-10-01 |
| facebookresearch/vjepa2 | `204698b45b3712590f06245fbfba32d3be539812`，2026-03-23 |
| FastWAM | `7faa71108368fbb3b6885649f112af607427a2d4`，2026-08-20 |
| FasterWAM | `83667817df0d4f823f39d90700e61ea2f432ac45`，2026-08-31 |
| NVIDIA/Cosmos | `0c9e2f1330b235c87dc77d7af489c78a901c4c9e`，2026-10-21 |
| NVIDIA/cosmos-framework | `0169db517edbe528e80ba4789667d5b9330f8f98`，2026-10-26 |

论文HTML与代码发布节奏可能不同。本文分别注明论文结果、当前代码参数和权重发布状态，没有把论文数字视为本项目实测。
