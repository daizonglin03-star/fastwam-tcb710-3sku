# TCB710 / FastWAM 控制修复与闭环验收

逐阶段的问题、修改、失败方案和实测记录见[全过程详细总结](TCB710_FastWAM_控制适配与训练闭环_全过程详细总结_20261103.md)。

2026-11-03 按用户要求清理过程产物，释放约 56.2 GiB；最终数据、权重、视频与验收证明保留，清理后重新审计通过。保留目录与历史元数据状态见 [outputs 说明](../outputs/README.md)及[清理记录](../outputs/cleanup_20261103/README.md)。

更新时间：2026-11-03T07:40:03.405613+08:00。控制适配已解决，本轮学习模型闭环验收已通过。

## 结果

| 检查 | 实测 |
| --- | --- |
| 正确专家目标经新接口执行 | 42/42 条、10,616 步全部通过 |
| 与专家实际末端轨迹的最大差异 | 2.522065759e-7 m，约 0.00025 mm |
| 运行时读取专家重置／跟踪等待丢弃动作 | 0 / 0 |
| 最终模型开发确认 | 14/14，包含五个历史失败位置 |
| 固定权重与配置后的正式验收 | **20/20 成功、零碰撞、零 tracking hold** |
| 正式验收组成 | 3 个固定基准位置 + 17 个新随机位置 |
| 每次实际抓取、抬升至少 40 mm | 全部满足；最小实测最大抬升 138.25 mm |
| 每次连续松爪且静止入篮 | 全部至少 20 步，约 1 秒 |
| 执行步数 | 226–257，平均 246.5，共 4930 步 |
| 日志、视频与权重核验 | 全部通过；20 段视频帧数与实际动作数逐条匹配 |

验收任务为 `wtnmc_box` 抓取并放入目标篮。初始物体 XY 以 `(0.17,-0.27)` m
为中心，在每轴 ±20 mm 的已采集范围内变化；当前场景、目标篮和物理配置保持固定。
正式验收位置种子为 `20265911`、动作种子为 `20265912`。
模型、采样参数与控制版本在整组验收期间保持固定。独立随机位置只用于本轮验收。

机器证据：[最终验收](../outputs/target_contract_fix/final_closed_loop_acceptance.json)。
原始逐次结果：`FastWAM/runs/tcb710_target_grip952_acceptance20/benchmark_summary.json`。
该目录每个子目录保留 `actions.jsonl`、`rollout_summary.json` 和双相机 MP4。

## 修复内容与训练量的关系

原始相对增量作用于控制器内部参考，专家还会在运动边界重置参考。
模型的 7D 输出没有重置位，相同增量无法确定正确参考；单纯增加数据不能修复这项接口缺陷。

现统一采用 `world_eef_target_downward_rotvec_v1`：世界 XYZ、相对于固定向下姿态的
旋转向量、连续夹爪命令，共 7 维。导出时离线折叠专家重置，在线完整设置目标，
再使用原生 IK、力矩伺服和物理接触。运行时无需专家重置事件，也不会因 tracking hold
丢弃新的目标。状态统一为实测末端位姿、夹爪关节位置与速度，共 8 维。
碰撞、工作空间、目标距离和停滞保护保持启用。

接口修复后，模型仍曾出现接近姿态误差、夹持滑落和释放碰撞。本轮扩充了这些实际失败状态的
专家纠正数据，并继续训练。最终采用每 4 步重规划、20 步去噪、时间平均范围 32、
零初始扩散噪声、FP32 动作累积与 FP32 动作头。
因此，本次解决包含控制契约修复、针对性数据扩充、学习更新及闭环执行配置优化。

`measured_grip_hold_v3` 仅使用模型夹爪命令和当前实测夹爪关节位置／速度，
部分闭合并减速时保留 0.014 rad 实测闭合余量，额外闭合最多为最强模型请求加 0.04 rad。
明确张爪持续两步后解除，最多保持 120 步。它不修改机械臂目标，不读取物体真值、
专家阶段或未来状态，不修改摩擦、执行器或碰撞配置。20 次验收日志已核验机械臂 6D 目标
在该处理前后完全一致。可选的放爪姿态保持、夹爪解码器和位置投影均关闭。

## 数据与最终权重

| 数据 | 轨迹 | 动作 |
| --- | ---: | ---: |
| 原普通训练与位置网格 | 600 | 144,944 |
| 早期专家恢复 | 150 | 42,590 |
| 后续实际策略失败状态纠正 | 202 | 54,338 |
| 合计训练 | **952** | **241,872** |
| 保留独立验证 | 50 | 12,059 |

纠正联合数据为 `outputs/v4_recovery_closed_loop202_lerobot`，300 次尝试中 202 条通过
质量检查。物理失败、短稳定尾和技术失败均未进入训练。全部训练示范末尾至少有 26 步
连续松爪静止入篮。物理初态、因果历史、原始起始 RGB 记忆、正式读取器、归一化和时钟审计
全部通过。50 条独立验证轨迹不参与训练。

最新训练为 `FastWAM/runs/tcb710_target_grip952`，从 `conservative923/online_step_001000.pt`
继续，仅更新 FP32 动作头及当前／起始 RGB 投影的 39,943 个参数。其余 944 个适配张量与
初始化权重逐位一致，编码器和其余主干冻结。动作头学习率 1e-6，两组投影 1e-5；
微批 8、累积 2，有效批次 16；纠正采样占 25%，其中一半强调最近 8 条。

在第 **1,000 次更新**、16,000 次观测后通过全部开发确认并停止训练。
最近纠正观测 2,038 次，采样计数已核实。当前离线验证损失为
0.004511489，初始化为 0.004456410；
最终成功结论来自实际闭环验收。

**使用此不可变 checkpoint：**

`FastWAM/runs/tcb710_target_grip952/online_step_001000.pt`

SHA256：`aa58571277c2ba68429336d6b3bbe75dbb3254d4cb8c270c1a0e7e1c8b5c530d`。

权重范围核查：`FastWAM/runs/tcb710_target_grip952/checkpoint1000_scope_audit.json`。
执行前源码快照：`FastWAM/runs/tcb710_target_grip952/frozen_code_before_acceptance.json`，
145 个源代码／配置文件在验收结束时校验一致。
启动时命令与数据审计哈希保存在 `FastWAM/runs/tcb710_grip952_plan.json`；
该文件在结束时仅更新完成状态、退出码与结束时间，
`training_plan_completion_audit.json` 已验证其余内容与启动哈希一致。
当前完成状态以本报告与 `current_training_and_data_status.json` 为准。

## 直接运行

```bash
/home/yhn/Documents/dzl/code_git_wam/FastWAM/scripts/run_tcb710_verified_sim.sh
```

默认从中心位置执行一次完整抓取放置，视频与逐步日志保存在
`FastWAM/runs/tcb710_verified_<时间>/`。可用 `--source-xy X Y` 指定范围内初始位置，
用 `--out 目录` 指定新的结果目录。`--preflight` 仅检查模型、统计和接口版本。
该脚本固定本次验收通过的权重、采样及夹持保持配置。

完整 20 次验收的实际命令保存在 `FastWAM/runs/tcb710_target_grip952.log`。
在仿真项目根目录重新审计已完成结果，可指定新的输出文件：

```bash
/home/yhn/miniforge3/envs/fastwam/bin/python \
  outputs/target_contract_fix/verify_dense_acceptance.py \
  --training runs/tcb710_target_grip952 \
  --out outputs/target_contract_fix/acceptance_recheck.json
```

审计器要求全部 20 次通过，核对训练范围、14 个开发位置、新随机位置、固定权重与源码、
所有动作日志、实际抬升、连续 20 步静止放置和全部视频帧数；未满足时不生成通过报告。

## 逐次正式验收

| 案例 | 动作步数 | 最大抬升 mm | 连续静止放置步数 | 结果 |
| --- | ---: | ---: | ---: | --- |
| center | 252 | 142.18 | 20 | 成功、无碰撞 |
| offset | 251 | 155.00 | 20 | 成功、无碰撞 |
| offset_opposite | 232 | 139.68 | 20 | 成功、无碰撞 |
| random_000 | 249 | 141.10 | 20 | 成功、无碰撞 |
| random_001 | 252 | 139.16 | 20 | 成功、无碰撞 |
| random_002 | 253 | 142.17 | 20 | 成功、无碰撞 |
| random_003 | 251 | 139.67 | 20 | 成功、无碰撞 |
| random_004 | 248 | 138.77 | 20 | 成功、无碰撞 |
| random_005 | 254 | 142.74 | 20 | 成功、无碰撞 |
| random_006 | 256 | 138.31 | 20 | 成功、无碰撞 |
| random_007 | 250 | 139.74 | 20 | 成功、无碰撞 |
| random_008 | 244 | 147.66 | 20 | 成功、无碰撞 |
| random_009 | 242 | 146.88 | 20 | 成功、无碰撞 |
| random_010 | 229 | 150.34 | 20 | 成功、无碰撞 |
| random_011 | 226 | 165.68 | 20 | 成功、无碰撞 |
| random_012 | 250 | 150.43 | 20 | 成功、无碰撞 |
| random_013 | 257 | 139.12 | 20 | 成功、无碰撞 |
| random_014 | 228 | 148.94 | 20 | 成功、无碰撞 |
| random_015 | 250 | 138.25 | 20 | 成功、无碰撞 |
| random_016 | 256 | 138.63 | 20 | 成功、无碰撞 |

## 项目测试与证据

- FastWAM：**156 passed**，日志 `FastWAM/runs/recent_correction_training_regression.log`。
- 仿真：**291 passed、19 subtests passed**，日志
  `outputs/target_contract_fix/placement_quality_full_regression.log`。
- 本轮保持上述控制与模型实现不变，新增正式入口已通过 shell 语法与实际 preflight 检查。
- 通过正式脚本额外运行一次真实闭环：254 步成功、零碰撞、20 步连续静止放置；
  `FastWAM/runs/tcb710_verified_launcher_smoke/` 保留视频与日志。该次单独验证入口，不计入上述独立 20 次。
- 控制证据：`outputs/target_contract_fix/control_extended_summary.json`。
- 数据审计：`closed_loop202_recovery_input_audit.json`、
  `closed_loop202_recovery_memory_audit.json`、
  `closed_loop202_recovery_official_input_audit.json`、
  `training952_terminal_stability_coverage.json`，均在 `outputs/target_contract_fix/`。
- 视觉抽查：[中心位置关键帧](../outputs/target_contract_fix/grip952_center_visual_qa.png)。

旧模型曾有独立 18/20、17/20 的未通过结果，均保留原始记录。
详细控制契约见 [FASTWAM_TARGET_CONTROL.md](FASTWAM_TARGET_CONTROL.md)，
此前各轮实验见 [历史记录](archive/FASTWAM_CLOSED_LOOP_HISTORY_20261103_0712.md)。
