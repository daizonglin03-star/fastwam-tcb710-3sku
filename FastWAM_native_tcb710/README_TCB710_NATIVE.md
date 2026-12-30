# TCB710：自建数据训练原生 FastWAM，完成仿真闭环

服务器存储已接入：后续 `runs/`、`exports/` 及数据生成项目 `outputs/` 的新文件自动写到服务器；旧数据保持原路径可读。详见 [存储配置与使用说明](docs/TCB710_REMOTE_STORAGE_20261109_ZH.md)。


三 SKU 当前路线与本轮机制对照结果见 [2026-11-06 执行路线](docs/TCB710_3SKU_MECHANISM_ROADMAP_20261106.md)。三 SKU 尚未通过验收；下文原单 SKU 的正式成绩有独立适用范围。

11月6日的采集、训练、全部检查成绩与诊断结论见 [2026-11-06 实验日报](docs/TCB710_EXPERIMENT_DAILY_LOG_20261106.md)。

最新进展见 [2026-11-08 配对监督与视觉层对照](docs/TCB710_P2_PAIRED_VISUAL_EXPERIMENT_20261108.md)：有效配对筛选局部改善，新增一层原视觉微调未见收益；尚未进入60次开发和300次正式验收。

本目录是独立 Git worktree：`FastWAM_native_tcb710/`。
官方模型源码 `src/` 与提交 `7faa71108368fbb3b6885649f112af607427a2d4` 一致。
相邻 `FastWAM/` 的增强版本、权重和关键入口保持，已核验 SHA256。

## 最终结果

原生模型开发测试 9/9；冻结后重新加载重复开发 9/9；独立正式验收 **20/20，零碰撞**。
导出的官方完整权重严格加载后，额外三位置测试 **3/3，零碰撞**。
正式结果的动作日志、实际抓取、至少 40 mm 抬升、松爪后连续 20 步静止入篮和视频帧数均通过审核。

这次结果属于无新增记忆／辅助网络的原生版本，不使用增强版此前的成绩。
机器可读交付证据：[runs/native_final/final_result.json](runs/native_final/final_result.json)。
完整验收：[result.json](runs/native_smallstep100_r11_acceptance/result.json)。
视频：[原生模型完整任务](runs/native_final/native_closed_loop_success.mp4)。

## 一键运行

```bash
cd '/home/yhn/Documents/dzl/code_git_wam/FastWAM_native_tcb710'
./scripts/run_tcb710_native_verified_sim.sh runs/my_native_task
```

输出目录必须尚不存在。可指定物体起始坐标和随机种子：

```bash
./scripts/run_tcb710_native_verified_sim.sh runs/my_native_task_2 0.185 -0.275 2026112401
```

入口固定使用已验收设置：20 次去噪、32 步预测、执行前 16 步、FP32 Euler 累加、原网络 BF16。
它自动选择本目录官方源码及已有 `fastwam` Python 环境，通过 `tcb710_sim` 环境运行用户 MuJoCo 场景。
输出包括 `rollout_summary.json`、`actions.jsonl`、逐帧观测和双相机视频。

完整权重为 `checkpoints/tcb710_native_r11/fastwam_tcb710_native.pt`（约 12.74 GiB），
请同时保留同名 `.json`、旁边的 `_normalization/`、本地基础资源、VAE 和任务文本缓存。
训练用的部分权重为 `runs/native_smallstep100_r11/step_000500.pt`。
当前完整部署入口不会读取原始训练 HDF5。

## 模型和任务

只使用官方 `FastWAM` 类及已有层，无新增模块／参数键、LoRA、初始图像记忆、状态历史、时钟、
控制参考 token、物体位置辅助网络或夹爪网络。
当前帧视觉 KV 只在本次预测中复用，不跨观察保存。

输入：当前外部 RGB＋腕部 RGB、当前 8 维实测机器人状态、任务文本。
外部 640×480 图像先裁剪 `[120,120,360,360]`，再缩放至 224²；腕部整图缩放至 224²；水平拼接。
状态是末端 XYZ、相对固定向下姿态的旋转向量、夹爪关节位置与速度。
文本为 `Pick up the wtnmc_box carton and place it in the target bin.`，实际经官方 T5 模板参与条件输入。

原生动作头输出世界 XYZ、旋转向量、夹爪命令共 7 维，通过已验证 IK 目标接口直接执行。
只限幅夹爪命令；没有 XYZ 投影、夹持保持、释放保持或专家阶段切换器。
碰撞、工作空间和原仿真保护继续启用，仿真物体真值只用于原有保护和评价。

单卡选择原有层部分微调，末轮训练 909,558,791 个已有参数，模型新增参数为 0。
目标是原动作 Flow Matching 速度 MSE，含官方时间权重与 padding 掩码；实际执行的前 16 步时间权重为 2。
未进行官方默认整网视频／动作联合训练，也未新增学习网络。

## 最后一轮数据和训练

真正有效的数据改进是离线专家使用已有 `max_reference_step_override`，将运动参考增量限制为 7.2 mm。
没有修改共享仿真源码或在线模型执行逻辑。原子技能参考重置仍如实记录，实际相邻绝对目标最大约 8.61 mm。
旧普通示范的目标可领先实测末端约 288 mm；新数据该距离全批次最多约 11 mm。

100 个起始位置的专家任务 100/100 成功，采集前按整条轨迹固定：

- 训练 80 条／38,034 个动作；验证 20 条／9,500 个动作。
- 原始数据：`runs/native_smallstep100_raw/`；官方导出：`runs/native_smallstep100_lerobot/`。
- 完整 HDF5／时序与物理质量检查通过；训练与验证无交叠。
- 官方读取器数值、文本、动作补齐逐值审核通过；全量状态／动作均无归一化限幅。

当前采样只用这 80 条；初始化权重之前已经经过普通及恢复数据训练，不能称为从头只用 80 条。
归一化继承以前已训练 600 条的同一统计文件，新验证轨迹不参与统计或梯度更新。
r11 从 r10 第 2,500 步继续，学习率 1e-5、微批次 2、累积 4、低位帧采样 25%。
第 500 次更新即通过开发检查，训练自动停止；验证 loss 0.311398→0.006239。

## 证据和范围

正式 20 次覆盖同一场景中 X=[0.15,0.19]、Y=[-0.29,-0.25] m，固定目标篮与固定任务文本；
其他场景、物体和指令组合不在本次验收范围。
正式共执行 8,639 个真实控制动作，单次 402～477 步，均实际抓取并稳定释放，零碰撞。
550 次重规划耗时中位数约 0.236 s、95 分位 0.246 s、最大 0.284 s。
视频以 20Hz 仿真时间编码；同步 RPC 结果不等同于严格墙钟 20Hz 异步控制测试。

三 SKU 默认场景现已改为从第一件原位置向机械臂一侧的并列布局。2026-11-05 扩采并审计后，各有 160 条普通训练示范、20 条验证示范，另含 125 条训练纠正，共 605 训练／60 验证；三件均在场、位置交换并作小范围随机抖动，逐条使用对应 prompt。第十二轮正在原生联合微调，三 SKU 目标尚未通过验收。当前“任选一件抓放”的训练与验收状态见[单次指定目标任务](docs/TCB710_SKU_SINGLE_TARGET.md)，原第二、第三件采集证据见[采集报告](docs/TCB710_SKU_COLLECTION_100.md)，本轮释放约 110.25 GiB 的记录见[存储清理](docs/TCB710_STORAGE_CLEANUP_20261105.md)。上述 20/20 成绩属于原模型和原布局，不能作为新多 SKU 模型成绩。

每一步问题、修改、失败、清理记录和最终证明见：

- [最终交付说明](docs/TCB710_NATIVE_FINAL.md)
- [完整开发记录](docs/TCB710_NATIVE_DEVELOPMENT.md)
- [官方输入审核](runs/native_smallstep100_input_audit/input_audit.json)
- [导出权重重载验证](runs/native_smallstep100_r11_export_reload/export_reload_audit.json)

2026-11-09 的三 SKU 持续实验见[当日日志](docs/TCB710_EXPERIMENT_DAILY_LOG_20261109.md)。
单卡扩展原有微调层时，`--optimizer-device cpu` 可将全部 FP32 优化器副本放到 CPU；
也可保持 `--optimizer-device cuda`，用可重复的 `--cpu-optimizer-prefix video_expert.blocks.28.ffn.`
仅移出指定已有参数的优化器副本和状态。两种方式保留同一全局梯度裁剪与 AdamW 超参数，
不改变模型或在线输入；跨设备浮点归约可能有细微数值差异，须在实验记录中说明。
未给出该前缀时，原优化器放置保持。此资源选项的真实四步更新、梯度与权重差异检查
见 `runs/three_sku_continuation_20261109/visual82_optimizer_placement_comparison.json`。

实验性保持约束可通过 `--reference-flow-cache PATH --reference-flow-weight 1` 显式启用。
默认权重为0，保留原损失；启用后在原Flow损失上增加固定初始化的速度场差MSE，
沿用时间权重、padding与动作前缀权重。这是训练目标扩展，不增加在线网络或输入。
缓存必须匹配初始化SHA、训练manifest、实际episode/frame、带噪动作和时间步；
不匹配会终止。缓存生成、原默认损失逐值对照及参考对齐审核见
`runs/three_sku_continuation_20261109/reference_flow_feature_audit.json`。
已完成数值审核及匹配闭环对照，尚未通过三SKU训练门槛，完整结果见当日日报。

仅适配视觉原层时，可显式加入 `--freeze-action-expert --freeze-proprio-encoder`。
它们在原有参数范围选择之后冻结整个动作专家（含head、action encoder、文本投影）
及状态编码器，默认关闭；仍需用原视觉参数选项指定可训练范围。
冻结参数不保证输出动作相同，视觉条件变化仍会改变动作。
真实batch1×accum6四步梯度与资源检查及876份保存张量的逐位冻结核验见
`runs/three_sku_continuation_20261109/visual_frozen53_resource4_gradient_audit.json`
与同资源目录的 `frozen_audit.json`；它们属于数值检查，不能当作任务成功成绩。

三SKU推理网页可通过项目根目录的 `./start_inference_web.sh` 一键启动，默认地址为
`http://127.0.0.1:8876/`。页面可选择已保留权重、查看每份权重的数据/方法说明与历史录像，
并执行独立的抓取指令演示。当前登记13份权重和6个已见布局；后续在
`configs/tcb710_inference_models.json` 添加条目并刷新目录即可。启动网页不恢复训练。
完整操作、此次推理执行方案及新增权重格式见[推理网页说明](docs/TCB710_INFERENCE_WEB_ZH.md)。
