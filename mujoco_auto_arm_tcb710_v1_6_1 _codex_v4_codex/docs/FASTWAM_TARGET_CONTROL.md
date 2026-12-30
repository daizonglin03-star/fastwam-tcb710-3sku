# FastWAM / TCB710 统一 IK 目标控制

当前结果（2026-11-03）：控制回归 42/42；grip952 固定模型闭环 20/20、零碰撞。最新权重、正式入口与逐次验收见 [最终报告](FASTWAM_CLOSED_LOOP_RESULT.md)。下文保留契约设计与各阶段复现记录。

过程产物已于 2026-11-03 按用户要求清理；最终训练、验证和控制证明来源保留。下文的早期导出命令属于历史记录，旧版导出目录可能仅剩元数据，现存文件以 [outputs 说明](../outputs/README.md)为准。

2026-11-02。工程根目录为 `mujoco_auto_arm_tcb710_v1_6_1 _codex_v4_codex`。

## 原因与修复

旧动作 `[dx,dy,dz,dRx,dRy,dRz,gripper]` 增量作用于控制器内部参考，
并不直接作用于当前实测末端。专家在原子运动边界重置参考，而模型的
7D 输出没有重置位。相同实测状态和增量无法唯一确定新参考；在线猜测
重置或取消等待，不能完整恢复这个缺失的信息。

新契约为 `world_eef_target_downward_rotvec_v1`，仍为 7D：

| 维度 | 定义 |
| --- | --- |
| 0–2 | 世界坐标系中的 IK 目标 XYZ，单位米 |
| 3–5 | 相对于固定向下姿态 XYZW `[0,1,0,0]` 的世界系旋转向量，单位弧度 |
| 6 | 原连续夹爪命令，范围 `[-1,1]` |

转换器先恢复 HDF5 中真实下发的增量，按原控制器顺序折叠动作前和
动作中的重置，产生每一步实际使用的 **IK 参考目标**。不能用下一帧
实测末端位置替代该目标，那样会遗漏伺服跟踪滞后。

在线适配器每一步完整设置位置与姿态参考，再通过原生 `env.step()`
执行 IK、限速力矩伺服及物理接触。运行时只接收 7D 目标，不读取
HDF5、不接收专家重置事件，也不会把跟踪误差较大的动作替换为零动作。

碰撞保护、工作空间与目标距离检查仍启用；静止不可达目标有停滞超时。
夹爪距离门控只阻止新增闭合，保留已有夹持命令，放爪始终允许。
门控独立记录，不改变机械臂目标。XYZ 是米制目标，不能整体裁剪到
`[-1,1]`；该范围仅适用于夹爪。

## 兼容边界

原始 HDF5 保留，Expert / 原动作回放接口保留。新训练必须重新导出并
重新计算 **仅训练集** 的归一化统计。旧 40 步微调权重不能直接用于
新契约。训练导出报告、checkpoint、仿真启动和逐步 RPC 都携带动作
版本；版本缺失或不匹配在发送动作前报错。

通用 Python 导出函数保留历史默认以兼容旧调用；两个导出命令行入口
默认采用新契约，历史诊断可显式指定 `normalized_relative_ik_pose`。
新训练配置将 `delta_action_dim_mask` 全设为 false，绝对目标的补帧不能
按相对位移归零。动作网络训练包含末段状态，并屏蔽补帧动作的损失。

训练导出可附带 `controller_observations.npz`：其中 `reference7` 是每帧
观测时刻已经存在的控制器参考，尚未应用下一动作前的专家重置。
在线端从当前控制器读取同一字段 `ik_reference7`。参考状态通过独立
上下文编码器提供给模型；它提供可在线
获取的运动历史，不提供未来专家目标、阶段标签或重置真值。数据文件的
SHA256 与训练准备清单绑定，防止行顺序或内容发生变化。

机器人实测状态也有独立版本。FastWAM 的 LIBERO 预训练输入前六维是
末端位置和旋转向量，并不是六个关节角。新命令行导出默认使用
`measured_eef_downward_rotvec_gripper_pos_vel_v1`：当前实测末端世界 XYZ、
相对于向下姿态的旋转向量、4C2 主动夹爪关节角与角速度，共 8 维。
4C2 只有一个独立夹爪自由度，后两维明确为位置和速度；并不声称它们
等同于 LIBERO 的两个手指关节。所有输入均是当前可测机器人状态。

旧关节输入版本为 `measured_arm7_gripper_joint_v1`。已有实验仍可复现，
新旧状态统计和权重不得混用。导出、训练准备、权重和在线握手均检查
状态版本；旧权重没有该字段时只按历史关节版本处理。切换状态语义后
继续训练旧适配权重时，必须明确重置状态编码器，防止沿用关节编码。

`outputs/target_contract_fix/fresh_pose_endpoint/summary.json` 已验证新状态
逐帧在线/离线一致性：245 步成功，最大状态分量差 `2.3235e-7`，
最大末端误差 `9.1263e-8 m`。新状态数据为
`outputs/v4_target30_pose_lerobot/{train,val}`，仍按独立 Episode 24/6 划分。

## 相对实测末端的模型动作

模型还可训练 `measured_eef_offset_world_rotvec_v1`：当前实测末端到 IK
完整目标的世界系位移与旋转增量，再加绝对夹爪命令。它通过已经折叠
专家重置的完整目标计算，不能把原始隐式参考增量直接改名使用。

正式 RPC 仍只接收完整世界目标。桥接器在每个实际执行步读取最新末端
姿态，把预测增量还原为完整目标；执行动作块时每一步均使用该步实际
状态。旋转采用四元数组合，不能直接相加旋转向量。模型的动作版本、
仅训练集统计和因果参考旁路都随之更新；参考旁路同样变换到当前实测
末端坐标，以保证离线与在线一致。该表示更接近预训练的相对运动语义。

`outputs/target_contract_fix/offset36_float32_regression.json`：36/36 成功，
8,681 步，最大末端误差 `2.4996e-5 m`（约 0.025 mm）。
`fresh_offset_endpoint/summary.json`：全新 RPC 仿真 245 步成功，最大
末端误差 `1.0721e-6 m`，专家重置事件和物理状态恢复均为 0。
这里仍然只是控制与坐标转换的验证，不代表模型预测已经成功。

相对动作数据为 `outputs/v4_target30_offset_lerobot/{train,val}`。导出时
显式加 `--action-space measured_eef_offset_world_rotvec_v1`。已存在的
绝对目标模型与数据保留；两种标签的统计和权重不能混用。

## 已验证的控制结果

`outputs/target_contract_fix/all_episode_float32_regression.json`：6/6 条成功，
共 1,442 步；末端最大误差 `7.9011e-8 m`，物体最大误差
`9.5414e-8 m`，碰撞 0、等待丢弃动作 0、运行时专家重置事件 0。
输入使用与 LeRobot 相同的 float32 精度。

`outputs/target_contract_fix/fresh_endpoint/summary.json`：正式 RPC 接口从
全新仿真启动，238 步成功完成抓取放置；恢复物理快照 0 次，运行时专家
重置事件 0 次。这里只验证专家目标命令的传输和执行，**不是模型成功率**。

全项目测试：`274 passed, 16 subtests passed`；FastWAM 侧 `63 passed`。
模型预测的闭环结果应以相应 `rollout_summary.json` 为准，离线损失下降
不能代替抓取成功。

后续补采 `outputs/v4_target_batch30/`：30/30 成功，物体位置独立随机
变化 ±20 mm，按 24/6 Episode 划分。新导出在
`outputs/v4_target30_lerobot/{train,val}`。
`outputs/target_contract_fix/batch30_float32_regression.json`：30/30 通过，
共 7,239 步，最大末端误差 `9.6647e-8 m`。加上首批数据，总共 36 条、
8,681 步控制回归全部通过。
`outputs/target_contract_fix/fresh_endpoint30/summary.json`：新批次独立
全新启动 RPC 测试，245 步完整成功。

## 重现

在本工程根目录：

```bash
MUJOCO_GL=egl /home/yhn/miniforge3/envs/tcb710_sim/bin/python \
  scripts/verify_fastwam_target_contract.py \
  outputs/v4_fastwam_smoke6/ep040000{0,1,2,3,4,5}.hdf5 \
  --out outputs/target_regression_new.json

MUJOCO_GL=egl /home/yhn/miniforge3/envs/tcb710_sim/bin/python \
  scripts/verify_fastwam_target_endpoint.py \
  --episode outputs/v4_fastwam_smoke6/ep0400001.hdf5 \
  --out outputs/target_endpoint_new

/home/yhn/miniforge3/envs/fastwam-export/bin/python \
  scripts/export_v4_fastwam_batch.py --batch outputs/v4_fastwam_smoke6 \
  --out-root outputs/v4_target_lerobot_new

PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MUJOCO_GL=egl \
  /home/yhn/miniforge3/envs/tcb710_sim/bin/python -m pytest -q
```

已导出新数据为 `outputs/v4_target_lerobot/{train,val}`，划分仍为 5 条训练、
1 条独立验证。复制项目里的批次清单可能保留旧绝对路径，导出和训练
会优先解析同一批次目录下的同名本地 Episode，新的桥接清单记录实际路径。

FastWAM 中运行新训练和闭环的脚本分别为 `scripts/tcb710_target_lora.py`、
`scripts/tcb710_v4_online.py`；批量闭环为 `scripts/tcb710_target_benchmark.py`，
同状态真实扩散推理评估为 `scripts/tcb710_target_teacher_eval.py`。

训练脚本保留 FP32 优化器主权重，避免 BF16 微小更新直接舍入；基础
FastWAM 权重文件不被覆盖。LoRA 仅安装在动作网络，另外训练动作编码、
输出头、机器人状态编码与参考状态编码，视频主干保持冻结。训练与在线
推理使用一致的首帧视觉缓存和动作去噪路径。

## 数据扩充与离线恢复采集

`outputs/v4_target_expand220` 新增 220/220 条成功且通过完整质量检查的
专家 Episode。通过 `scripts/merge_fastwam_batches.py` 与原 30 条合并成
`outputs/v4_target_batch250`，保留原批次的训练/验证归属，得到 200/50。
合并使用硬链接，原始 HDF5 不修改。继续训练时检查初始权重的训练来源，
拒绝把它已经见过的 Episode 换入当前验证集。

`scripts/tcb710_v4_online.py --capture-recovery` 可在学习策略实际到达的
早期未抓取状态保存物理快照。该功能只生成离线采集输入，不改变在线
动作或观测。`scripts/collect_fastwam_recovery.py --rollouts ... --out ...`
从这些快照启动新的专家抓放 Episode，保留完整原生 IK、碰撞保护与物理。
只把成功且通过完整质量检查的恢复轨迹送入训练。同一次策略运行的快照
彼此相关，因此恢复数据全部为训练数据，独立普通 Episode 仍负责验证。

`outputs/v4_recovery_offset30` 的首次 12 次尝试中，7 条成功并通过质量
检查，5 条物理失败保留且不进入训练。7 条成功轨迹初始 qpos、qvel、ctrl
均与策略快照完全相同，见
`outputs/target_contract_fix/recovery_initialization_regression.json`。
这些是**专家恢复成功**，不代表 FastWAM 自主成功。

普通 APPROACH/GRASP 会保留起始腕部姿态，不能直接覆盖策略已经转偏的
状态。恢复采集额外记录 `RECOVERY_CLEARANCE`：必要时先张爪、竖直抬高，
再通过原生记录动作归正腕部，之后执行普通抓放。该动作只用于离线专家
采集，在线模型控制不调用它。新恢复样本包含完整纠偏动作及真实物理。
一条 308 步归正恢复轨迹的相对动作回归通过，最大末端误差
`4.6312e-7 m`，运行时专家重置事件和等待丢弃动作均为 0，见
`outputs/target_contract_fix/recovery_rotation_control_regression.json`。

训练可用 `--recovery-train-dir`、`--recovery-probability` 混合训练恢复数据；
核验动作/状态版本、控制参考旁路校验和和验证集排除。恢复数据沿用主训练集
的统计，不接触验证统计。`--grad-accum-steps` 在 FP32 主参数上平均微批次
梯度，`--rank` 可无损扩展已有 LoRA 容量。训练来源、有效观测数与具体参数
保存在 checkpoint 和 `run_config.json`。

可选 `--temporal-ensemble` 对重叠规划中**同一未来时间步**的完整目标
取均值，行为沿用 FastWAM 官方 LIBERO ActionEnsembler。该选项只用于
模型预测，不参与专家目标控制回归。所有预测、执行目标、裁剪、夹爪门控、
碰撞、抬升与抓取结果分别记录在闭环日志中。

## 恢复输入的因果一致性（2026-11-02 后续）

恢复采集现在保留策略当时的控制器参考，而不是在录制开始前将它替换为
实测末端。策略原先的实测历史通过 `initial_policy_context_json` 保存，
导出为每条 Episode 的 `history_before8`，训练窗口会接续这段真实历史。
专家采集自身的后续参考重置仍记录为动作标签转换事件，不混入观测。

MuJoCo 的 `mj_step` 在积分后可能保留上一次内部求值的末端运动学；恢复
后调用 `mj_forward` 会刷新它。导出优先核验完整状态一致；出现此类末端
刷新差异时，必须以原策略关节记录证明初始关节一致，并核验夹爪实测值。
差异明确记入导出报告的 `initial_observation_refresh_delta8`。
当前观测来自恢复后的实际录制，旁路只提供此前历史，不替造当前末端位姿。

`outputs/v4_recovery_context61` 共 59 次尝试，31 条成功且通过质量检查，
导出为 `outputs/v4_recovery_context_lerobot`，9,237 步，全部仅用于训练。
`scripts/verify_fastwam_recovery_context.py` 对 31 条逐项核验初始 qpos、qvel、
ctrl、控制参考和此前历史，全部通过；报告为
`outputs/target_contract_fix/recovery_context31_input_regression.json`。
末端位置刷新差异最大约 0.8155 mm。这些成功属于离线专家恢复，不能作为
学习策略自主抓放成功率。

全项目回归为 279 passed、16 subtests passed，FastWAM 侧为 67 passed。
普通专家数据保持 200/50 的独立 Episode 训练/验证划分。恢复数据没有状态
或动作触发归一化的 [-5,5] 截断。当前继续训练目录为 FastWAM 下的
`runs/tcb710_target250_context_recovery31`，最终验收读取真实闭环结果。

批量验收脚本 `scripts/tcb710_target_benchmark.py` 支持 `--random-trials N`
及 `--repeats M`，在原三处位置之外，加入预先固定种子的独立随机初始位置
和多组动作噪声种子；完整计划在执行前写入 `benchmark_plan.json`。

第二轮 `outputs/v4_recovery_context_round2` 从修复历史后的策略实际状态
补采，18 次中 16 条成功。两轮共 47 条成功恢复，13,661 步，完整目标
导出在 `outputs/v4_recovery_context_union_absolute_lerobot`。对应物理与
历史审计为 `outputs/target_contract_fix/recovery_context_union_absolute_input_regression.json`。

完整目标的普通专家统计对腕部角度范围较窄；原读取器将归一化值裁到
[-5,5]，会损坏新恢复数据的部分旋转标签（X 轴约 0.615%、Y 轴约 1.618%）。
后续训练通过 `--unclipped-normalization` 保留已有线性坐标尺度，完整保留
这些物理上有效的数值；训练数据、控制参考、历史和在线输入使用同一编码。
checkpoint 明确保存 `normalization_clipping=false`；旧权重缺少该字段时
继续按原编码读取。启动前审计整个恢复集的动作、状态、参考和历史往返误差，
禁止静默训练已经截断的标签。

`outputs/target_contract_fix/unclipped_recovery_reader_regression.json` 使用
真实 LeRobot 读取器验证一条 0.4082784 rad 腕部目标（归一化为 11.2708588），
还原误差 0，训练与在线编码一致。该设置只修复数据归一化，仍使用原生
IK、物理、工作空间和碰撞保护。FastWAM 回归现为 69 passed。
当前完整目标训练为 `runs/tcb710_target250_absolute_unclipped47`。

`--fixed-action-noise` 可让同一次闭环的各次重规划使用相同扩散种子，
不同验收 trial 仍使用独立种子。恢复快照默认覆盖前 400 步的未抓取状态，
每 16 步保存一次；可用 `--recovery-max-step` / `--recovery-every` 调整，
以覆盖策略晚于专家正常时间才接近物体的状态。

晚期状态批次 `outputs/v4_recovery_absolute_late` 为 48/48 成功，三轮共
95 条恢复、26,330 步，导出为 `outputs/v4_recovery_physical_union_lerobot`。
普通数据仍为 200 条训练、50 条独立验证。

完整目标的不同 XYZ 轴统计范围不同，同样米制误差在原归一化 MSE 下
权重可相差约 155 倍。`--action-tolerances .005 .005 .005 .05 .05 .05 .01`
按位置 5 mm、旋转向量分量 0.05 rad、夹爪命令 0.01 的误差尺度加权。
权重与 `(normalizer.scale * tolerance)^-2` 成比例，再归一化到均值 1；
相同米制 XYZ 误差因此得到相同位置损失。checkpoint 保存实际容差和权重。
该训练对照为 FastWAM 下 `runs/tcb710_target250_physical_recovery`。

可使用 `--micro-batch-size 2 --grad-accum-steps 2`，每次优化更新采样 4 个
观测。首帧 VAE 逐样本编码，视觉缓存与动作专家按批处理；不同补帧长度
的样本保持相同观测权重。训练日志与 checkpoint 明确区分 micro batch、
梯度累积、实际观测采样次数。FastWAM 测试现为 73 passed。
训练内的在线验收比较 4/16 步执行块及两种扩散噪声方式，成功参数记录
为 `online_success_settings`，独立验收按实际成功的设置复测。
