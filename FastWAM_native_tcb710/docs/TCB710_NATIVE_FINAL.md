# 原生 FastWAM 自建数据训练与 MuJoCo 推理：最终交付

日期：2026-11-04。独立项目：`/home/yhn/Documents/dzl/code_git_wam/FastWAM_native_tcb710`。

## 1. 已完成的目标

保留原有增强版，另建无新增记忆和辅助网络的独立版本，用用户仿真生成的数据训练 FastWAM，
再将训练权重加载回同一 MuJoCo 场景，实际完成抓取、抬升、搬运和松爪入篮。

| 检查 | 结果 | 含义 |
| --- | --- | --- |
| 官方模型源码 | 与 `7faa71108368fbb3b6885649f112af607427a2d4` 相同 | `src/` 未被新增记忆或辅助模块修改 |
| 原生训练第 500 步开发检查 | 9/9，零碰撞 | 训练在首次通过后自动停止 |
| 冻结后重新加载、重复开发 | 9/9，零碰撞 | 权重与运行设置固定后再次通过 |
| 独立正式闭环 | **20/20，零碰撞** | 新噪声和 17 个独立随机位置，完整物理任务 |
| 官方完整导出严格加载、独立闭环 | **3/3，零碰撞** | 验证最终交付模型文件实际可用 |
| 增强版保留检查 | 通过 | 关键入口、模型源码、已验证权重和旧验收文件 SHA256 未变 |

机器可读结果：[最终结果](../runs/native_final/final_result.json)。
独立正式证明：[正式验收](../runs/native_smallstep100_r11_acceptance/result.json)。
完整导出重载：[验证结果](../runs/native_smallstep100_r11_export_reload/export_reload_audit.json)。
最后一键入口实测结果另保存在 `runs/native_final_launcher_smoke/`。

这些是本次独立原生版本的结果，不把增强版此前的 20/20 转记为原生结果。
本次验收覆盖固定场景、固定目标篮、指定起始位置范围和固定任务文本，不代表所有物体和任意指令都已测试。

## 2. 直接运行

```bash
cd '/home/yhn/Documents/dzl/code_git_wam/FastWAM_native_tcb710'
./scripts/run_tcb710_native_verified_sim.sh runs/my_native_task
```

可选物体初始 XY 与随机种子：

```bash
./scripts/run_tcb710_native_verified_sim.sh runs/my_native_task_2 0.185 -0.275 2026112401
```

输出目录必须是新目录，程序不会覆盖旧结果。一键脚本固定使用已验收的完整权重与动作生成设置，
并自动选择原生项目源码、`fastwam` Python 及 `tcb710_sim` 仿真环境。

等价底层命令：

```bash
env PYTHONPATH=src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MUJOCO_GL=egl \
  /home/yhn/miniforge3/envs/fastwam/bin/python scripts/tcb710_native_online.py \
  --checkpoint checkpoints/tcb710_native_r11/fastwam_tcb710_native.pt \
  --out runs/my_native_direct --source-xy 0.17 -0.27 --seed 2026112401 \
  --denoise-steps 20 --chunk-steps 16 --fp32-flow
```

每次输出：

| 文件 | 用途 |
| --- | --- |
| `rollout_summary.json` | 实际成功、碰撞、抬升高度、稳定释放步数 |
| `actions.jsonl` | 每步模型预测、下发动作、实测反馈和推理耗时 |
| `rollout_dual_camera.mp4` | 真实闭环双相机视频 |
| `frames/` | 仿真当前观察和逐帧图像 |
| `simulator_stdout.log` / `simulator_stderr.log` | 仿真执行与保护信息 |

通用脚本的默认执行长度与本次验收不同，复现最终模型请使用上述一键入口或完整参数。

## 3. 最终模型与必需资源

完整官方布局权重：

`checkpoints/tcb710_native_r11/fastwam_tcb710_native.pt`，约 12.74 GiB。

SHA256：

```text
462185296ec07dfe804ca33f6d97fab7107f793926de37a13ac9b5176268aaaf
```

同时保留：

- `fastwam_tcb710_native.json`：来源、完整权重哈希、训练元数据。
- `fastwam_tcb710_native_normalization/`：动作／状态归一化及数据来源 manifest。
- 本项目 `checkpoints/` 中的官方基础资源和 VAE。
- `data/text_embeds_cache/tcb710/`：实际任务的 T5 文本条件缓存。
- 原生 `src/`、运行脚本、用户原仿真场景和既有 Python 环境。

部分训练权重：`runs/native_smallstep100_r11/step_000500.pt`，SHA256：

```text
36100a3ddf1825185fe0f7cdeb6ff19f866e4df3b42bf24a7aadd18d5cba74c4
```

部署完整模型不需要读取原始训练 HDF5。继续训练和数据审计时仍需要保留数据与来源。
完整导出只覆盖官方已有张量；模型键集合和张量形状与基础官方布局完全一致。

## 4. 网络改了什么、没有加入哪些学习模块

最终网络直接使用官方 `FastWAM` 类和已有层，没有新建参数键、LoRA 或附加网络。
原生 `src/` 与官方提交逐文件一致，工程改动集中在独立数据、训练、审核及仿真接入脚本。

模型输入：

1. 当前外部与腕部 RGB。
2. 当前实测 state8：末端 XYZ、相对固定向下姿态的旋转向量、夹爪关节位置和速度。
3. 固定任务文本。

没有初始视觉记忆、状态历史编码器、步数／时钟 token、控制参考 token、物体位姿辅助网络、
源坐标锚点或夹爪解码网络。当前帧 KV 只为本次动作生成缓存计算，不跨观察保留任务记忆。
上下文长度为原有 128 个文本位置加原有 proprio token，共 129。

单张 RTX 5090 32 GB 无法按现配置全量训练约 6B 参数模型，因此训练已有层的子集：
末 16 动作块、动作编码器／头、proprio 编码器、末 9 视频块 K/V、前接的末 6 视频块 Q/O、
patch embedding，以及一个原有视觉 FFN。末轮可训练原有参数 909,558,791 个，新增参数 0。
模型参数 BF16，优化器使用 FP32 主副本。

这是使用 FastWAM 原网络进行部分参数微调，未执行官方默认整网视频／动作联合训练。
没有通过增加记忆或辅助网络替代使用 FastWAM 训练自建数据的目标。

## 5. 训练 loss 是什么

是动作 Flow Matching 的速度预测 MSE，不是简单把最终去噪动作直接与标签做一次 MSE。
训练先将归一化真实动作与标准高斯噪声按官方时间规则混合，
网络预测官方 scheduler 的速度目标，再对速度预测误差平方求均值。

计算还包括：真实动作 padding 掩码、官方时间采样及时间权重。
末轮对实际部署的前 16 个 horizon 步赋时间权重 2，其余为 1；7 个动作维度保持等权。
验证 loss 不使用部署前缀额外权重，保持统一官方动作损失诊断。
末轮没有使用 XYZ 额外维度权重、辅助物体损失、记忆损失或新增分类头。

末轮验证 loss 从 0.311398 降到 0.006239。不同数据集的 loss 不直接横向比较，
低 loss 不能替代物理任务验收；此前多轮低 loss 仍抓放失败的记录完整保留。

## 6. 数据怎样采集、是否有 prompt

数据来自用户自己的 MuJoCo 场景，用现有专家任务控制器真实执行并记录双 RGB、实测机器人状态、
世界目标动作、物理状态及质量评价信息。没有将专家阶段或仿真物体位置作为策略输入。

固定任务指令：

```text
Pick up the wtnmc_box carton and place it in the target bin.
```

按官方模板送入 T5：

```text
A video recorded from a robot's point of view executing the following instruction: Pick up the wtnmc_box carton and place it in the target bin.
```

文本不只是写在文件里，确实通过官方缓存作为模型条件参与训练和推理。
但本次只有一个任务文本，未验证多指令语言泛化。

最后一批采集 10×10 网格，X=[0.15,0.19]、Y=[-0.29,-0.25] m。
采集前就固定 80 次训练、20 次验证；100 次全部完成真实任务并通过质量筛选。
训练 38,034 个动作，验证 9,500 个动作，动作长度 459～491，观察数始终为动作数+1。
终止观察不配造额外动作，完整轨迹划分避免相邻窗口泄漏到验证集。

最终图像处理与在线一致：外部原始 640×480 先裁剪 `[120,120,360,360]` 再缩放 224²，
腕部全帧缩放 224²，拼接 224×448。保存原生 RGB 和物理状态，不保存模型不用的深度。
数值标签来自官方 LeRobot 导出；RGB 从来源 HDF5 按相同裁剪读取。

最终训练当前只采样新 80 条，但初始化权重此前已经经过旧普通和恢复示范训练，
不能称为从头只用 80 条。归一化继承之前已训练 600 条的数值尺度，当前新验证集不参与统计。
训练／验证全量归一化检查零限幅，官方读取器状态、动作、文本和补齐抽样逐值相同。

证据：

- [数据物理质量](../runs/native_smallstep100_raw/final_physical_quality_audit.json)
- [官方输入审核](../runs/native_smallstep100_input_audit/input_audit.json)
- [训练来源 manifest](../runs/native_smallstep100_frozen600_prepared/data_manifest.json)
- [最终训练配置](../runs/native_smallstep100_r11/run_config.json)

## 7. 这次真正有效的修改

最初原生模型可在部分位置完成，但边界抓取和释放不稳定。不断增大训练量、加入恢复数据、
解冻更多原有层、改变动作坐标、改变去噪或执行块长度，都没有单独完成九位置验收。

进一步检查发现，专家原始动作基于内部 IK 参考，目标可大幅领先当前实测末端。
即使将 `speed_scale` 改为 0.5，参考步长仍可达约 120 mm。仅收紧到位容差只能改善闭爪瞬间，
全轨迹参考目标仍可领先当前末端约 257 mm。小的预测／路径差异可能造成物理执行明显分叉。

最终在独立离线专家采集器中调用现有 `max_reference_step_override`，将运动参考增量限制为 7.2 mm。
不修改共享仿真源码，不改变机器人物理、相机、碰撞保护或在线学习策略执行。
原子技能的参考重置如实记录，因此全批次相邻绝对目标最大约 8.61 mm。
新批次目标到当前实测末端距离最大约 11 mm、95 分位约 9.93 mm；采集任务 100/100 成功。

| 数据指标 | 原普通 600 条 | 先收紧到位的 132 条 | 最后小步长批次 |
| --- | ---: | ---: | ---: |
| 目标到当前末端距离 95 分位 | 133.54 mm | 112.44 mm | 9.93 mm |
| 目标到当前末端最大距离 | 288.29 mm | 256.80 mm | 11.00 mm |
| 相邻目标差最大值 | 138.09 mm | 121.63 mm | 8.61 mm |
| 对应原生开发结果 | 多轮失败 | 最好 4/5 | **9/9** |

以这个小步长数据从保留原生权重续训 500 次后，九开发和正式 20 次均通过。
这次有效解决方案是改进可学习的离线示范及其数据／控制关系，保留原生网络。
由于初始化、训练阶段和数据也有前后变化，不把该结果描述为严格单变量实验或唯一原因证明。
原先控制接口回归 42/42 证明动作合同正确，但从未意味着任意模型预测都能完成任务。

## 8. 正式验收标准、视频及耗时

冻结模型后，先重复开发九位置，再执行正式 20 次：3 个基础位置使用新噪声，另 17 个随机位置。
正式位置种子 2026112201，动作种子 2026110392。模型没有用这些正式试验的结果补训练。

每条要求：实际抓取；最大抬升至少 40 mm；松爪后连续 20 步静止入篮，速度小于 0.02 m/s；
无碰撞、无 tracking_hold；模型 XYZ／旋转预测与下发值相同；视频帧数=动作数+1。
审核同时确认无新增记忆／辅助网络、无夹持保持和位置投影。

正式 20 次共 8,639 个动作，单次 402～477，抬升约 135.4～144.3 mm。
550 次模型重规划耗时中位数 0.2358 s、95 分位 0.2457 s、最大 0.2839 s。
每块执行 16 个 20Hz 仿真步，即 0.8 s 仿真时长；重规划均小于该时长。
当前同步 RPC 没有实现严格墙钟 20Hz 异步控制调度，视频按仿真时间编码。

[完整真实闭环视频](../runs/native_final/native_closed_loop_success.mp4)。
所有正式视频位于 `runs/native_smallstep100_r11_acceptance/acceptance20/case_000` 至 `case_019`。

![真实模型闭环关键帧](assets/native_verified_task_storyboard.jpg)

## 9. 保留内容与过程清理

保留增强版及其最终权重、全部相关训练数据、最终原生完整权重／部分权重、关键原生候选、
原始配置、训练日志、动作日志、视频和质量审核。没有删除最终版所依赖的数据资源。

按用户授权清理未通过验收的原生中间权重，逐文件先记录路径、字节数和 SHA256。
本轮第二次清理约 65.28 GiB，第三次约 22.91 GiB；较早清理另有独立记录。
没有把本次实验数据大批清除，便于复现和继续训练。
记录位于 `runs/native_process_checkpoint_cleanup_20261104_round2.json`、
`runs/native_process_checkpoint_cleanup_20261104_round3.json` 及更早清理记录。

## 10. 全部逐步过程

这里汇总最终交付；完整开发记录保留每一轮失败、修改、实测结果、停止原因，
包括 OOM 调度失误、归一化限幅说明更正、对 can_geom 名称的澄清及失败诊断：

[TCB710_NATIVE_DEVELOPMENT.md](TCB710_NATIVE_DEVELOPMENT.md)

## 11. 继续用自己的数据采集和训练

重新采集同类小步长数据，使用新目录和新 episode 编号：

```bash
env MUJOCO_GL=egl OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  /home/yhn/miniforge3/envs/tcb710_sim/bin/python scripts/tcb710_native_collect.py \
  --config configs/tcb710_native_smallstep_expert.json \
  --out runs/my_smallstep100_raw --grid-size 10 --validation-episodes 20 \
  --start-id 650000 --seed 20261125 --reference-step-cap 0.0072 --workers 4
```

采集时停止其他 GPU 训练和评测。每条真实执行后完成原质量筛选，失败保留但不进入成功示范。
`--workers 4` 只并行四条独立专家采集；单卡训练仍单独运行。

用已有最终数据重现 r11 的训练配置，可直接使用现成的已审核 prepared 目录，输出另选新目录：

```bash
env PYTHONPATH=src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MUJOCO_GL=egl \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /home/yhn/miniforge3/envs/fastwam/bin/python scripts/tcb710_native_train.py \
  --prepared runs/native_smallstep100_frozen600_prepared \
  --out runs/my_native_retraining --init runs/native_steady196_r10/step_002500.pt \
  --steps 8000 --batch 2 --accum 4 --lr 0.00001 --seed 20261121 \
  --action-blocks 16 --video-kv-blocks 9 --video-qo-blocks 6 --video-patch --video-ffn-blocks 1 \
  --first-action-weight 2 --weighted-action-steps 16 --low-source-sample-probability 0.25 \
  --eval-every 500 --online-every 500 --online-positions grid9 \
  --online-chunk-steps 16 --online-fp32-flow --stop-on-development-pass
```

最终运行在第 500 步通过开发并停止，不需要强行训练满 8,000 步。
若换新数据，使用 `tcb710_native_data_export.py --split train|val` 分别官方导出，
再由 `tcb710_native_data.py --train-export ... --validation-export ...` 准备数据并运行输入审核。
模型续训必须匹配归一化；继承已训练历史尺度时显式指定 `--normalization-from ... --historical-normalization`。
不要把新统计文件直接配到旧权重上冒充同一动作尺度。

新训练得到的模型仍需冻结后重新运行正式验收；本次 20/20 只对应当前交付权重和固定设置。
