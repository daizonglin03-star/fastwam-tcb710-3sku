# 三SKU实验日汇总 · 2026-11-09

更新时间：2026-11-09T22:13:28.287068+08:00。完整审核来源更新于 2026-11-09T22:11:36.911009+08:00。

**最终目标尚未达到。** 最好保留权重仍为 `wrist384_53_refine800/step_000400.pt`：历史固定训练17/18（黄绿6、红6、蓝白5），另一个固定训练噪声历史14/18（5/5/4），两组均零碰撞、零错抓。当前环境复测有波动，不能称稳定达到17/18。没有开发60或正式300验收成绩。

原17同权重复测已完成并审核9条：7成功、1碰撞、0错抓，两条历史成功变失败。原两轮36计划自适应改为优先因果诊断，完整18轮次0、第二轮未运行；全部部分结果保留，9次单列，不进入完整检查点分母。

新增可复核产出：固定动作512回放和原生RGB检查v2均完成。相同动作下，double物理状态和编译模型逐值一致，内存到服务器PNG内容错误0；差异在渲染输出、预处理之前已存在，同状态重复渲染也有微差。1548次同输入预处理全部一致。裁剪图像差异最大5像素/帧、通道值1；未量化原生大数组的差值幅度，所有数组保留。这些是诊断回放，0自主任务，不证明微差是所有任务失败的单独原因。

平衡18完整纠正池已通过QA并用于末动作块候选：完整200为13/18、3碰撞0错抓，按预登记规则同步止损，无201更新。90预测用例/89不同观测的两模型面板显示XYZ误差14.671638→14.662263mm，几乎未拟合；下一步以有效学习与任务鲁棒性为依据，不盲目延长。

216次冻结预测已完成：相同输入在重复预测及两个独立模型进程间逐值一致；18对观测中4对实测RGB不同，前16步XYZ最大差0.890007mm。已据此登记平衡74原Flow/微RGB匹配对照，仅一组对训练专家/成功参考的RGB施加1–5像素、通道值±1扰动；同500M原参数、采样、噪声、LR、参考保持，验证/在线保持。完整4步资源审核通过，峰值21.507781GiB、未选参数逐值不变。无扰动完整200步为11/18、4碰撞、0错抓，整组审核通过。微扰动已启动，尚无已审核完整成绩。两组按登记规则串行完成后，再运行已登记的180次新阶段预测；单次18组间差异仅作描述性筛选。

新增离线标签比对：18条纠正含14条直接对齐抓取、4条撤离再接近。17个可与历史成功路径配对的起点，前16步位置目标平均相差20.196mm，夹爪目标角相差0.10843rad。输入RGB不逐值相同，不能称同观测矛盾标签或单一退化原因；0任务、0更新、原数据未改。完整证据见balanced18_reference_label_overlap。

本日配对筛选、纠正数据课程、端点监督、视觉扩展和最终动作监督都已实际运行。有效配对18组/8组同400步均为1/9；小数据课程最好12/18；腕部裁剪适配和低学习率阶段提高到17/18。其后的广视觉、全去噪最终动作监督及10倍学习率对照均未超过该候选。上述结果只支持各自实验条件，不能把跨课程工程候选当单因素消融。

当前活动：`balanced74_micro_RGB_augmented_training_running`，进程 `1203318`。保持原策略的权重0/100对照使用同55/72、原17初始化、同500M原参数范围、同种子/学习率/实际采样。权重0完整200/400为15/14成功，碰撞2/3；权重100完整200/400为14/13成功，碰撞4/3，均无错抓。新增参考梯度上限0.5对照为16/13成功（5/5/6、6/3/4），碰撞1/3，错抓0。三组400步实际采样/学习率、完整任务、冻结参数和分项梯度审核均通过；没有超过原17。

保持参考为496个当前RGB/state8观测上的原17重新生成动作，来自31条已有训练成功轨迹；不是496次或31次新增自主任务。数据、噪声来源、原记录差异和源权重SHA均有审核。保留的promotion噪声流与这些参考隔离。

已审核的完整检查共 1404 次任务：已见训练 1368 次、重复开发 36 次。它们重复使用同批场景，不能合并成泛化成功率。诊断、专家回放和数值/梯度检查另列，不进入本表任务分母。

以下每个实验按“成功数最多→碰撞/错抓最少→较早步数”列出其已审核最佳检查。链接直接定位逐任务结果；全部检查点在文末。

## 重复开发9任务

| 实验 | 步数 | 成功 | 黄绿/红/蓝白 | 碰撞 | 错抓 | IK保护 |
|---|---:|---:|---|---:|---:|---:|
| [all18](../runs/three_sku_continuation_20261109/all18/online_000400/benchmark_summary.json) | 400 | 1/9 | 1/0/0 | 1 | 0 | 0 |
| [qualified8](../runs/three_sku_continuation_20261109/qualified8/online_000400/benchmark_summary.json) | 400 | 1/9 | 1/0/0 | 2 | 0 | 0 |

## 已见训练18任务

| 实验 | 步数 | 成功 | 黄绿/红/蓝白 | 碰撞 | 错抓 | IK保护 |
|---|---:|---:|---|---:|---:|---:|
| [balanced18_lastblock_reference100_lr2e7](../runs/three_sku_continuation_20261109/balanced18_lastblock_reference100_lr2e7/online_000200/benchmark_summary.json) | 200 | 13/18 | 6/4/3 | 3 | 0 | 0 |
| [balanced74_micro_RGB_pair/control](../runs/three_sku_continuation_20261109/balanced74_micro_RGB_pair/control/online_000200/benchmark_summary.json) | 200 | 11/18 | 5/2/4 | 4 | 0 | 0 |
| [bestlocal53_focused](../runs/three_sku_continuation_20261109/bestlocal53_focused/online_000800/benchmark_summary.json) | 800 | 10/18 | 5/2/3 | 6 | 0 | 0 |
| [capacity48_m1](../runs/three_sku_continuation_20261109/capacity48_m1/online_001600/benchmark_summary.json) | 1600 | 12/18 | 5/2/5 | 0 | 0 | 0 |
| [correction4_final_reference100_lr2e6](../runs/three_sku_continuation_20261109/correction4_final_reference100_lr2e6/online_000200/benchmark_summary.json) | 200 | 4/18 | 1/1/2 | 2 | 0 | 0 |
| [correction4_head15367_reference100](../runs/three_sku_continuation_20261109/correction4_head15367_reference100/online_000200/benchmark_summary.json) | 200 | 10/18 | 5/3/2 | 6 | 0 | 0 |
| [dagger_augmented59](../runs/three_sku_continuation_20261109/dagger_augmented59/online_000400/benchmark_summary.json) | 400 | 5/18 | 4/0/1 | 0 | 0 | 0 |
| [dagger_baseline48](../runs/three_sku_continuation_20261109/dagger_baseline48/online_000400/benchmark_summary.json) | 400 | 9/18 | 5/2/2 | 4 | 0 | 0 |
| [flow52_baseline](../runs/three_sku_continuation_20261109/flow52_baseline/online_000800/benchmark_summary.json) | 800 | 11/18 | 4/3/4 | 6 | 0 | 0 |
| [flow52_endpoint](../runs/three_sku_continuation_20261109/flow52_endpoint/online_000800/benchmark_summary.json) | 800 | 9/18 | 4/2/3 | 4 | 0 | 0 |
| [joint53_original](../runs/three_sku_continuation_20261109/joint53_original/online_000400/benchmark_summary.json) | 400 | 8/18 | 4/1/3 | 8 | 0 | 0 |
| [late4_local53](../runs/three_sku_continuation_20261109/late4_local53/online_000800/benchmark_summary.json) | 800 | 7/18 | 4/1/2 | 7 | 0 | 0 |
| [local52_focused](../runs/three_sku_continuation_20261109/local52_focused/online_001200/benchmark_summary.json) | 1200 | 12/18 | 5/3/4 | 3 | 0 | 0 |
| [partial82_focused](../runs/three_sku_continuation_20261109/partial82_focused/online_001200/benchmark_summary.json) | 1200 | 3/18 | 2/0/1 | 5 | 0 | 0 |
| [precision53_y4](../runs/three_sku_continuation_20261109/precision53_y4/online_000800/benchmark_summary.json) | 800 | 11/18 | 6/1/4 | 5 | 0 | 0 |
| [refine400_baseline53](../runs/three_sku_continuation_20261109/refine400_baseline53/online_000400/benchmark_summary.json) | 400 | 15/18 | 5/4/6 | 1 | 0 | 0 |
| [refine400_noise_local55](../runs/three_sku_continuation_20261109/refine400_noise_local55/online_000400/benchmark_summary.json) | 400 | 15/18 | 6/4/5 | 2 | 0 | 0 |
| [refine400_policy_reference0_55](../runs/three_sku_continuation_20261109/refine400_policy_reference0_55/online_000200/benchmark_summary.json) | 200 | 15/18 | 6/5/4 | 2 | 0 | 0 |
| [refine400_policy_reference100_55](../runs/three_sku_continuation_20261109/refine400_policy_reference100_55/online_000200/benchmark_summary.json) | 200 | 14/18 | 6/4/4 | 4 | 0 | 0 |
| [refine400_policy_reference100_gradclip05_55](../runs/three_sku_continuation_20261109/refine400_policy_reference100_gradclip05_55/online_000200/benchmark_summary.json) | 200 | 16/18 | 5/5/6 | 1 | 0 | 0 |
| [refine400_pregrasp55](../runs/three_sku_continuation_20261109/refine400_pregrasp55/online_000400/benchmark_summary.json) | 400 | 13/18 | 6/2/5 | 2 | 0 | 0 |
| [refine400_pregrasp55_basepool](../runs/three_sku_continuation_20261109/refine400_pregrasp55_basepool/online_000400/benchmark_summary.json) | 400 | 12/18 | 6/3/3 | 4 | 0 | 0 |
| [refine400_reference55](../runs/three_sku_continuation_20261109/refine400_reference55/online_000300/benchmark_summary.json) | 300 | 16/18 | 6/6/4 | 2 | 0 | 0 |
| [refine400_replay_late4](../runs/three_sku_continuation_20261109/refine400_replay_late4/online_000200/benchmark_summary.json) | 200 | 13/18 | 6/3/4 | 4 | 0 | 0 |
| [refine400_solver53](../runs/three_sku_continuation_20261109/refine400_solver53/online_000400/benchmark_summary.json) | 400 | 15/18 | 6/4/5 | 2 | 0 | 0 |
| [refine400_solver_motor53](../runs/three_sku_continuation_20261109/refine400_solver_motor53/online_000200/benchmark_summary.json) | 200 | 13/18 | 6/4/3 | 1 | 0 | 0 |
| [refine400_solver_motor_lr2e6_53](../runs/three_sku_continuation_20261109/refine400_solver_motor_lr2e6_53/online_000200/benchmark_summary.json) | 200 | 15/18 | 6/4/5 | 3 | 0 | 0 |
| [refine400_visual_expand53](../runs/three_sku_continuation_20261109/refine400_visual_expand53/online_000200/benchmark_summary.json) | 200 | 14/18 | 5/5/4 | 3 | 0 | 0 |
| [refine400_visual_frozen53](../runs/three_sku_continuation_20261109/refine400_visual_frozen53/online_000400/benchmark_summary.json) | 400 | 14/18 | 6/3/5 | 3 | 0 | 0 |
| [visual82_ffn1](../runs/three_sku_continuation_20261109/visual82_ffn1/online_000800/benchmark_summary.json) | 800 | 3/18 | 2/0/1 | 4 | 0 | 0 |
| [wrist384_53](../runs/three_sku_continuation_20261109/wrist384_53/online_000800/benchmark_summary.json) | 800 | 10/18 | 3/4/3 | 5 | 0 | 0 |
| [wrist384_53_chunk8](../runs/three_sku_continuation_20261109/wrist384_53_chunk8/online_001200/benchmark_summary.json) | 1200 | 9/18 | 3/3/3 | 7 | 0 | 0 |
| [wrist384_53_matched1200](../runs/three_sku_continuation_20261109/wrist384_53_matched1200/online_001200/benchmark_summary.json) | 1200 | 14/18 | 5/5/4 | 4 | 0 | 0 |
| [wrist384_53_refine800](../runs/three_sku_continuation_20261109/wrist384_53_refine800/online_000400/benchmark_summary.json) | 400 | 17/18 | 6/6/5 | 0 | 0 | 0 |
| [wrist384_refine400_fixed_noise](../runs/three_sku_continuation_20261109/wrist384_refine400_fixed_noise/online_000400/benchmark_summary.json) | 400 | 8/18 | 4/2/2 | 4 | 0 | 0 |
| [wrist384_refine_average](../runs/three_sku_continuation_20261109/wrist384_refine_average/online_000000/benchmark_summary.json) | 0 | 12/18 | 6/3/3 | 4 | 0 | 0 |

## 数据、诊断与资源

新有效配对版本采用12条通过原QA且可分的分支，训练631/验证72；后续所有局部课程仅使用已有训练布局/策略状态。72验证及冻结归一化隔离保留，开发/正式失败没有回流训练。局部纠正是否改善必须以完整抓放为准。

同观测切换prompt、纯噪声去噪、已对准物理抓持、BF16/FP32精度和重复梯度等诊断均有独立证据。单观测更高学习率能降低拟合误差，但相同高学习率的完整任务未超过原17。FP32只读面板的XYZ误差约增加2.82%；原17每次重规划复用同Gaussian完整为8/18、4碰撞。因此当前继续使用BF16网络、FP32积分和fresh噪声。

本次续接此前清理4份被同组保留权重超过/替代的历史归档，释放8.54867GiB；本轮再退役joint53/late4/visual82/partial82四份已完成且劣于原17的归档，核查无初始化或teacher依赖，释放8.42082GiB。0/100、梯度限制以及新候选的数值检查权重各在真实审核后退役，正式训练从原17重载。原17/M1/高LR200核对SHA，原始HDF5/动作/视频0删除。删除项保留完整非张量元数据、原SHA和不可恢复标志。当天早前清理详见逐日日志及各retirement/cleanup清单。

原17唯一失败是偏心抓持后运输掉落。原专家从224/288两处抓持状态续接均在第一步因倾角35.59/41.57度触发原保护，随后动作不足32无法形成合格QA；0/2进入训练，失败HDF5/日志保留。改从同一路径物体未移动的96/160两处状态，用原撤离再接近分支，2/2通过原QA：448/475动作、约142.25/142.24mm抬升、篮内稳定尾48步、干扰物位移0。新57训练manifest/原72验证及归一化隔离审核通过，裁剪0；专家成功不当作模型自主成功。

四个实际HDF5纠正起点53..56的12次只读完整去噪诊断：原17首16步XYZ平均误差约17.24/31.24/24.59/25.56mm；160步起点夹爪目标角MAE约0.11446rad。实际HDF5输入与原策略记录略有差异，始终使用HDF5自身RGB/state8和对应专家目标，未替换输入。

## 后续决策

0/100/参考梯度限制对照均已完整结束。四纠正起点500M最终动作候选在完整200只有4/18、2碰撞后主动早停；15367参数范围对照完整200为10/18（5/3/2）、6碰撞、0错抓，亦自适应早停。两组均没有400权重或成绩。head组保留10条原成功、丢失7条，case11未修复；前200仅范围不同，实际采样/LR/冻结参数/完整动作与视频审核通过。中断前208行日志全部保留，但唯一验收权重为step200；额外8次未保存更新不进入任何任务成绩。head停止的安全条件是在查看部分结果后增加，已明确记录，不能称原预登记规则。

固定4起点×3噪声的head候选XYZ误差为13.98/26.79/22.08/23.58mm，相对原17下降约8%–19%；500M候选局部下降更多，却只有4/18完整成功。当前证据显示起点拟合改善不足以保住整条抓放能力，不能简单延长该课程。已补齐18个实际训练策略状态的完整纠正轨迹，每SKU6，共6923专家动作。首批17条中16通过；红case1/frame160因APPROACH跟踪距离峰值44.6917mm超过原25mm失败，原件保留。改从同场景更早合法frame96补采通过，最大跟踪10.9110mm。最终17新+已有1条形成74唯一训练来源，原72验证、stats和腕裁剪保持、裁剪0。原动作末块29/head/action_encoder共33,615,879参数的温和LR2e-7候选已登记启动，视觉/proprio冻结，采用完整轨迹混合与成功策略保持；实际阶段见活动状态和对应日志。

新增服务器存储已接通，原runs/exports/仿真outputs的新文件实际写入192.168.110.26:/fastwam_data，旧本地数据保留；HDF5/PyTorch mmap/旧manifest/权重SHA及自动挂载验证通过。新增约1.6TiB可用空间已解除存储瓶颈，本轮没有删除历史HDF5/动作/视频。见 [存储说明](TCB710_REMOTE_STORAGE_20261109_ZH.md)。

短元数据缓存隔离测试：80×32KiB小文件总流程约3.02→0.34秒；跨进程HDF5/torch mmap/COW及96张双次覆写PNG逐字节与逐像素检查通过。同一head200训练case0原记录437步/93.7秒，短缓存复跑457步/21.7秒，恢复原缓存复跑443步/80.7秒，三次均成功零事件。两次复跑都未逐值复现历史完整RGB/动作，因此不能宣称严格轨迹等价或通用提速比例；差异并非只在新缓存下出现。19:15确认实验writer关闭后，已正常重启服务并重新启用短元数据缓存，服务器映射正常；两个完整轨迹严格重复审核false均保留。两条复跑单列为存储诊断，不进入上方主实验任务分母。

验收顺序：训练18全过零事件→预留噪声18全过零事件→复用开发9→开发60（每SKU≥18/20，9/51单列）→冻结正式300（每SKU≥95/100，零碰撞/错抓）→扩大随机位置/朝向。单组训练预算结束不代表整个目标停止。

完整叙述见 [当日日志](TCB710_EXPERIMENT_DAILY_LOG_20261109.md)，实时状态见 [交接记录](../runs/three_sku_continuation_20261109/ACTIVE_HANDOFF.md)，本次对照见 [专门报告](../runs/three_sku_continuation_20261109/POLICY_REFERENCE_REPORT.md)。

<details>
<summary>全部已审核检查点索引</summary>

| 实验 | 步数 | 成功 | 黄绿/红/蓝白 | 碰撞 | 错抓 | IK保护 |
|---|---:|---:|---|---:|---:|---:|
| [all18](../runs/three_sku_continuation_20261109/all18/online_000200/benchmark_summary.json) | 200 | 0/9 | 0/0/0 | 0 | 0 | 0 |
| [all18](../runs/three_sku_continuation_20261109/all18/online_000400/benchmark_summary.json) | 400 | 1/9 | 1/0/0 | 1 | 0 | 0 |
| [balanced18_lastblock_reference100_lr2e7](../runs/three_sku_continuation_20261109/balanced18_lastblock_reference100_lr2e7/online_000200/benchmark_summary.json) | 200 | 13/18 | 6/4/3 | 3 | 0 | 0 |
| [bestlocal53_focused](../runs/three_sku_continuation_20261109/bestlocal53_focused/online_000400/benchmark_summary.json) | 400 | 8/18 | 5/1/2 | 5 | 0 | 0 |
| [bestlocal53_focused](../runs/three_sku_continuation_20261109/bestlocal53_focused/online_000800/benchmark_summary.json) | 800 | 10/18 | 5/2/3 | 6 | 0 | 0 |
| [bestlocal53_focused](../runs/three_sku_continuation_20261109/bestlocal53_focused/online_001200/benchmark_summary.json) | 1200 | 9/18 | 5/2/2 | 6 | 0 | 0 |
| [capacity48_m1](../runs/three_sku_continuation_20261109/capacity48_m1/online_000400/benchmark_summary.json) | 400 | 4/18 | 4/0/0 | 3 | 0 | 0 |
| [capacity48_m1](../runs/three_sku_continuation_20261109/capacity48_m1/online_000800/benchmark_summary.json) | 800 | 6/18 | 4/0/2 | 0 | 0 | 0 |
| [capacity48_m1](../runs/three_sku_continuation_20261109/capacity48_m1/online_001200/benchmark_summary.json) | 1200 | 11/18 | 6/1/4 | 1 | 0 | 0 |
| [capacity48_m1](../runs/three_sku_continuation_20261109/capacity48_m1/online_001600/benchmark_summary.json) | 1600 | 12/18 | 5/2/5 | 0 | 0 | 0 |
| [capacity48_m1](../runs/three_sku_continuation_20261109/capacity48_m1/online_002000/benchmark_summary.json) | 2000 | 10/18 | 5/2/3 | 3 | 0 | 0 |
| [correction4_final_reference100_lr2e6](../runs/three_sku_continuation_20261109/correction4_final_reference100_lr2e6/online_000200/benchmark_summary.json) | 200 | 4/18 | 1/1/2 | 2 | 0 | 0 |
| [correction4_head15367_reference100](../runs/three_sku_continuation_20261109/correction4_head15367_reference100/online_000200/benchmark_summary.json) | 200 | 10/18 | 5/3/2 | 6 | 0 | 0 |
| [dagger_augmented59](../runs/three_sku_continuation_20261109/dagger_augmented59/online_000400/benchmark_summary.json) | 400 | 5/18 | 4/0/1 | 0 | 0 | 0 |
| [dagger_augmented59](../runs/three_sku_continuation_20261109/dagger_augmented59/online_000800/benchmark_summary.json) | 800 | 5/18 | 3/1/1 | 0 | 0 | 0 |
| [dagger_baseline48](../runs/three_sku_continuation_20261109/dagger_baseline48/online_000400/benchmark_summary.json) | 400 | 9/18 | 5/2/2 | 4 | 0 | 0 |
| [dagger_baseline48](../runs/three_sku_continuation_20261109/dagger_baseline48/online_000800/benchmark_summary.json) | 800 | 8/18 | 4/1/3 | 4 | 0 | 1 |
| [flow52_baseline](../runs/three_sku_continuation_20261109/flow52_baseline/online_000400/benchmark_summary.json) | 400 | 7/18 | 4/1/2 | 7 | 0 | 0 |
| [flow52_baseline](../runs/three_sku_continuation_20261109/flow52_baseline/online_000800/benchmark_summary.json) | 800 | 11/18 | 4/3/4 | 6 | 0 | 0 |
| [flow52_endpoint](../runs/three_sku_continuation_20261109/flow52_endpoint/online_000400/benchmark_summary.json) | 400 | 6/18 | 4/0/2 | 6 | 0 | 0 |
| [flow52_endpoint](../runs/three_sku_continuation_20261109/flow52_endpoint/online_000800/benchmark_summary.json) | 800 | 9/18 | 4/2/3 | 4 | 0 | 0 |
| [joint53_original](../runs/three_sku_continuation_20261109/joint53_original/online_000400/benchmark_summary.json) | 400 | 8/18 | 4/1/3 | 8 | 0 | 0 |
| [joint53_original](../runs/three_sku_continuation_20261109/joint53_original/online_000800/benchmark_summary.json) | 800 | 7/18 | 4/1/2 | 7 | 0 | 1 |
| [late4_local53](../runs/three_sku_continuation_20261109/late4_local53/online_000400/benchmark_summary.json) | 400 | 3/18 | 3/0/0 | 11 | 0 | 0 |
| [late4_local53](../runs/three_sku_continuation_20261109/late4_local53/online_000800/benchmark_summary.json) | 800 | 7/18 | 4/1/2 | 7 | 0 | 0 |
| [late4_local53](../runs/three_sku_continuation_20261109/late4_local53/online_001200/benchmark_summary.json) | 1200 | 5/18 | 3/0/2 | 10 | 0 | 0 |
| [local52_focused](../runs/three_sku_continuation_20261109/local52_focused/online_000400/benchmark_summary.json) | 400 | 9/18 | 5/1/3 | 5 | 0 | 0 |
| [local52_focused](../runs/three_sku_continuation_20261109/local52_focused/online_000800/benchmark_summary.json) | 800 | 10/18 | 5/2/3 | 3 | 0 | 0 |
| [local52_focused](../runs/three_sku_continuation_20261109/local52_focused/online_001200/benchmark_summary.json) | 1200 | 12/18 | 5/3/4 | 3 | 0 | 0 |
| [partial82_focused](../runs/three_sku_continuation_20261109/partial82_focused/online_000400/benchmark_summary.json) | 400 | 1/18 | 1/0/0 | 6 | 0 | 0 |
| [partial82_focused](../runs/three_sku_continuation_20261109/partial82_focused/online_000800/benchmark_summary.json) | 800 | 1/18 | 1/0/0 | 4 | 0 | 0 |
| [partial82_focused](../runs/three_sku_continuation_20261109/partial82_focused/online_001200/benchmark_summary.json) | 1200 | 3/18 | 2/0/1 | 5 | 0 | 0 |
| [precision53_y4](../runs/three_sku_continuation_20261109/precision53_y4/online_000400/benchmark_summary.json) | 400 | 6/18 | 3/1/2 | 9 | 0 | 0 |
| [precision53_y4](../runs/three_sku_continuation_20261109/precision53_y4/online_000800/benchmark_summary.json) | 800 | 11/18 | 6/1/4 | 5 | 0 | 0 |
| [precision53_y4](../runs/three_sku_continuation_20261109/precision53_y4/online_001200/benchmark_summary.json) | 1200 | 10/18 | 5/2/3 | 5 | 0 | 0 |
| [qualified8](../runs/three_sku_continuation_20261109/qualified8/online_000200/benchmark_summary.json) | 200 | 0/9 | 0/0/0 | 1 | 0 | 0 |
| [qualified8](../runs/three_sku_continuation_20261109/qualified8/online_000400/benchmark_summary.json) | 400 | 1/9 | 1/0/0 | 2 | 0 | 0 |
| [refine400_baseline53](../runs/three_sku_continuation_20261109/refine400_baseline53/online_000400/benchmark_summary.json) | 400 | 15/18 | 5/4/6 | 1 | 0 | 0 |
| [refine400_noise_local55](../runs/three_sku_continuation_20261109/refine400_noise_local55/online_000200/benchmark_summary.json) | 200 | 13/18 | 6/2/5 | 1 | 0 | 0 |
| [refine400_noise_local55](../runs/three_sku_continuation_20261109/refine400_noise_local55/online_000400/benchmark_summary.json) | 400 | 15/18 | 6/4/5 | 2 | 0 | 0 |
| [refine400_policy_reference0_55](../runs/three_sku_continuation_20261109/refine400_policy_reference0_55/online_000200/benchmark_summary.json) | 200 | 15/18 | 6/5/4 | 2 | 0 | 0 |
| [refine400_policy_reference0_55](../runs/three_sku_continuation_20261109/refine400_policy_reference0_55/online_000400/benchmark_summary.json) | 400 | 14/18 | 6/3/5 | 3 | 0 | 0 |
| [refine400_policy_reference100_55](../runs/three_sku_continuation_20261109/refine400_policy_reference100_55/online_000200/benchmark_summary.json) | 200 | 14/18 | 6/4/4 | 4 | 0 | 0 |
| [refine400_policy_reference100_55](../runs/three_sku_continuation_20261109/refine400_policy_reference100_55/online_000400/benchmark_summary.json) | 400 | 13/18 | 6/3/4 | 3 | 0 | 0 |
| [refine400_policy_reference100_gradclip05_55](../runs/three_sku_continuation_20261109/refine400_policy_reference100_gradclip05_55/online_000200/benchmark_summary.json) | 200 | 16/18 | 5/5/6 | 1 | 0 | 0 |
| [refine400_policy_reference100_gradclip05_55](../runs/three_sku_continuation_20261109/refine400_policy_reference100_gradclip05_55/online_000400/benchmark_summary.json) | 400 | 13/18 | 6/3/4 | 3 | 0 | 0 |
| [refine400_pregrasp55](../runs/three_sku_continuation_20261109/refine400_pregrasp55/online_000400/benchmark_summary.json) | 400 | 13/18 | 6/2/5 | 2 | 0 | 0 |
| [refine400_pregrasp55_basepool](../runs/three_sku_continuation_20261109/refine400_pregrasp55_basepool/online_000400/benchmark_summary.json) | 400 | 12/18 | 6/3/3 | 4 | 0 | 0 |
| [refine400_reference55](../runs/three_sku_continuation_20261109/refine400_reference55/online_000100/benchmark_summary.json) | 100 | 12/18 | 5/3/4 | 5 | 0 | 0 |
| [refine400_reference55](../runs/three_sku_continuation_20261109/refine400_reference55/online_000200/benchmark_summary.json) | 200 | 15/18 | 6/4/5 | 3 | 0 | 0 |
| [refine400_reference55](../runs/three_sku_continuation_20261109/refine400_reference55/online_000300/benchmark_summary.json) | 300 | 16/18 | 6/6/4 | 2 | 0 | 0 |
| [refine400_reference55](../runs/three_sku_continuation_20261109/refine400_reference55/online_000400/benchmark_summary.json) | 400 | 15/18 | 6/4/5 | 3 | 0 | 0 |
| [refine400_replay_late4](../runs/three_sku_continuation_20261109/refine400_replay_late4/online_000100/benchmark_summary.json) | 100 | 12/18 | 6/3/3 | 5 | 0 | 0 |
| [refine400_replay_late4](../runs/three_sku_continuation_20261109/refine400_replay_late4/online_000200/benchmark_summary.json) | 200 | 13/18 | 6/3/4 | 4 | 0 | 0 |
| [refine400_replay_late4](../runs/three_sku_continuation_20261109/refine400_replay_late4/online_000300/benchmark_summary.json) | 300 | 12/18 | 6/2/4 | 4 | 0 | 0 |
| [refine400_replay_late4](../runs/three_sku_continuation_20261109/refine400_replay_late4/online_000400/benchmark_summary.json) | 400 | 13/18 | 6/3/4 | 4 | 0 | 0 |
| [refine400_solver53](../runs/three_sku_continuation_20261109/refine400_solver53/online_000200/benchmark_summary.json) | 200 | 14/18 | 6/4/4 | 3 | 0 | 0 |
| [refine400_solver53](../runs/three_sku_continuation_20261109/refine400_solver53/online_000400/benchmark_summary.json) | 400 | 15/18 | 6/4/5 | 2 | 0 | 0 |
| [refine400_solver_motor53](../runs/three_sku_continuation_20261109/refine400_solver_motor53/online_000200/benchmark_summary.json) | 200 | 13/18 | 6/4/3 | 1 | 0 | 0 |
| [refine400_solver_motor53](../runs/three_sku_continuation_20261109/refine400_solver_motor53/online_000400/benchmark_summary.json) | 400 | 13/18 | 4/4/5 | 2 | 0 | 0 |
| [refine400_solver_motor_lr2e6_53](../runs/three_sku_continuation_20261109/refine400_solver_motor_lr2e6_53/online_000200/benchmark_summary.json) | 200 | 15/18 | 6/4/5 | 3 | 0 | 0 |
| [refine400_solver_motor_lr2e6_53](../runs/three_sku_continuation_20261109/refine400_solver_motor_lr2e6_53/online_000400/benchmark_summary.json) | 400 | 14/18 | 6/3/5 | 4 | 0 | 0 |
| [refine400_visual_expand53](../runs/three_sku_continuation_20261109/refine400_visual_expand53/online_000200/benchmark_summary.json) | 200 | 14/18 | 5/5/4 | 3 | 0 | 0 |
| [refine400_visual_expand53](../runs/three_sku_continuation_20261109/refine400_visual_expand53/online_000400/benchmark_summary.json) | 400 | 14/18 | 6/4/4 | 3 | 0 | 0 |
| [refine400_visual_frozen53](../runs/three_sku_continuation_20261109/refine400_visual_frozen53/online_000200/benchmark_summary.json) | 200 | 12/18 | 6/2/4 | 4 | 0 | 0 |
| [refine400_visual_frozen53](../runs/three_sku_continuation_20261109/refine400_visual_frozen53/online_000400/benchmark_summary.json) | 400 | 14/18 | 6/3/5 | 3 | 0 | 0 |
| [visual82_ffn1](../runs/three_sku_continuation_20261109/visual82_ffn1/online_000400/benchmark_summary.json) | 400 | 1/18 | 1/0/0 | 5 | 0 | 0 |
| [visual82_ffn1](../runs/three_sku_continuation_20261109/visual82_ffn1/online_000800/benchmark_summary.json) | 800 | 3/18 | 2/0/1 | 4 | 0 | 0 |
| [visual82_ffn1](../runs/three_sku_continuation_20261109/visual82_ffn1/online_001200/benchmark_summary.json) | 1200 | 2/18 | 2/0/0 | 5 | 0 | 0 |
| [wrist384_53](../runs/three_sku_continuation_20261109/wrist384_53/online_000400/benchmark_summary.json) | 400 | 5/18 | 2/1/2 | 10 | 0 | 0 |
| [wrist384_53](../runs/three_sku_continuation_20261109/wrist384_53/online_000800/benchmark_summary.json) | 800 | 10/18 | 3/4/3 | 5 | 0 | 0 |
| [wrist384_53_chunk8](../runs/three_sku_continuation_20261109/wrist384_53_chunk8/online_001200/benchmark_summary.json) | 1200 | 9/18 | 3/3/3 | 7 | 0 | 0 |
| [wrist384_53_matched1200](../runs/three_sku_continuation_20261109/wrist384_53_matched1200/online_000400/benchmark_summary.json) | 400 | 6/18 | 2/1/3 | 9 | 0 | 0 |
| [wrist384_53_matched1200](../runs/three_sku_continuation_20261109/wrist384_53_matched1200/online_000800/benchmark_summary.json) | 800 | 11/18 | 5/3/3 | 4 | 0 | 0 |
| [wrist384_53_matched1200](../runs/three_sku_continuation_20261109/wrist384_53_matched1200/online_001200/benchmark_summary.json) | 1200 | 14/18 | 5/5/4 | 4 | 0 | 0 |
| [wrist384_53_refine800](../runs/three_sku_continuation_20261109/wrist384_53_refine800/online_000400/benchmark_summary.json) | 400 | 17/18 | 6/6/5 | 0 | 0 | 0 |
| [wrist384_53_refine800](../runs/three_sku_continuation_20261109/wrist384_53_refine800/online_000800/benchmark_summary.json) | 800 | 15/18 | 6/4/5 | 3 | 0 | 0 |
| [wrist384_refine400_fixed_noise](../runs/three_sku_continuation_20261109/wrist384_refine400_fixed_noise/online_000400/benchmark_summary.json) | 400 | 8/18 | 4/2/2 | 4 | 0 | 0 |
| [wrist384_refine_average](../runs/three_sku_continuation_20261109/wrist384_refine_average/online_000000/benchmark_summary.json) | 0 | 12/18 | 6/3/3 | 4 | 0 | 0 |
| [balanced74_micro_RGB_pair/control](../runs/three_sku_continuation_20261109/balanced74_micro_RGB_pair/control/online_000200/benchmark_summary.json) | 200 | 11/18 | 5/2/4 | 4 | 0 | 0 |

</details>
