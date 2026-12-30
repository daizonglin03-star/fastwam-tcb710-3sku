# HDF5 v3 开发与验收报告

日期：2026-10-27（Asia/Shanghai）。任务范围为数据采集、协议、标签、时间对齐和验证；无训练、Adapter 或控制策略调整。

## 修改文件清单

| 文件 | 原有功能 | 本次修改 | 涉及运动控制算法 |
| --- | --- | --- | --- |
| `autoarm/hdf5_episode.py` | v2 流式 RGBD、Motion、Physics State 与历史读取 | v3；按 F/N 分域写入；原始 Action、Reset、任务语言、GT；追加回滚和完成前校验；v1/v2/v3 分支读取；专用标签读取；详细验证输出 | 否 |
| `autoarm/executor.py` | 限额检查、原有控制调用、碰撞末步记录 | 调用前复制原始 Action 并启动 Recorder 的事件观察；原有 env.step、步骤计数、碰撞处理、节拍保持 | 否，仅采集 Hook |
| `autoarm/runner.py` | 创建环境、配置场景和执行任务 | configure_world 后向 Recorder 传实际任务和场景，保存真实起点与目标 | 否 |
| `autoarm/config.py` | 配置默认值、校验和历史配置加载 | 可选 instruction、language、save_ground_truth，兼容省略字段的旧配置 | 否 |
| `autoarm/tcb710_env.py` | 原生机器人、4C2 诊断、控制与物理环境 | 增加纯读取 get_ground_truth；原有接触诊断增加确切左右 touch 标记 | 否，step/reset/物理流程均未修改 |
| `autoarm/replay.py` | 七项读取接口、State/Action Replay | 兼容 v3；模型/机器人/控制器/动作空间/引擎/事件检查；初始参考恢复；内部 Reset 次数核对；物体误差比较 | 否 |
| `scripts/validate_episode.py` | 历史格式及 HDF5 验证 CLI | HDF5 路径复用完整 v3 验证并输出 shape、任务、结果与时序；不加载历史视频检查依赖 | 否 |
| `scripts/collect_batch.py` | 默认 24 Worker 进程隔离采集 | v3 按 complete 和 episode_result 分类；保持调度、Worker 上限和默认值 | 否 |
| `tests/test_hdf5_episode.py` | v2、异常、历史 v1 与回放测试 | v3 Action 真下发 Hook、未裁剪指令、GT、Reset 边界、任务语言、失败/截断/异常、写入回滚、v1/v2 Fixture、兼容和回放保护 | 否 |
| `tests/test_depth_capture.py` | 原生 metric depth 与 RGB 对齐 | 补充 v3 Action、GT 长度和时间区间检查 | 否 |
| `tests/test_dataops_v168.py` | 批量采集工具测试 | 补充 v3 的 CLI 退出码 1、物理失败、截断和技术异常的分类回归 | 否 |
| `tests/test_physics_replay.py` | 历史快照恢复与动作回放 | 补充 v3 真 MuJoCo qpos/qvel 倒序恢复与内部 Reset 不匹配拒绝 | 否 |
| `README_HDF5.md` | v2 协议说明 | 完整 v3 字段、单位、坐标系、来源、对齐、必选性、语义与兼容说明 | 否 |
| `docs/HDF5_V3_VALIDATION.md` | 无 | 本报告 | 否 |

`skills.py`、`sim_env.py`、`tcb710_control.py`、`tcb710_model.py`、`gripper_4c2.py` 和 `contact_profiles.py` 与修改前快照 SHA256 相同。已有 Viewer 继续使用七项读取返回结构，无需修改。未新增 Python 依赖。

## 新字段协议

每个字段的 Shape、dtype、单位、坐标系、数据来源、对齐和必选性详见 [README_HDF5.md](../README_HDF5.md) 的字段表及任务 / 控制器事件说明。

核心 Action `[N,7] float32` 永远保存；物理标签使用单独开关，支持性与采集状态明确声明。额外保存 `state/controller_reset_during_action[N]`，避免把环境内部碰撞 Reset 错记为下一 Action 前的 Reset。所有 GT 都有 simulation_ground_truth / observation 元信息。

## 真实 Episode

使用推荐配置、真实 MuJoCo 与 EGL 渲染采集，未替换 RGB 或物理引擎：

| 验收项 | 实际结果 |
| --- | --- |
| 文件 | `outputs/hdf5_v3_smoke.hdf5`（约 139 MiB） |
| Schema | `autoarm_hdf5_episode_v3` |
| Task Type | `pick_place_can` |
| Instruction | `Pick up the can and place it in the target bin.` |
| Language / Source / Valid | en / automatic / true |
| Robot / Controller | TCB710 + 4C2 / IK_POSE |
| 实际控制器版本 | `tcb710_mass_scaled_velocity_servo_v1_grip_linear_v2_fast_guard1` |
| Control Steps / Action Count | 242 / 242 |
| Frame Count | 243 |
| External + Wrist RGB | 各 `[243,480,640,3]` uint8 |
| External + Wrist Depth | 各 `[243,480,640]` float32，m |
| EEF Pose | `[243,7]` float32，World XYZW |
| Joint / Joint Velocity | 各 `[243,8]` float32 |
| Can Pose | `[243,7]` float32，World XYZW |
| Can Velocity | `[243,6]` float32，World linear + angular |
| Pad Touch / Normal Force | 各 `[243,2]`，左右固定，uint8 / float32 |
| Grasped / In Target | 各 `[243]` uint8 |
| Time Alignment | Image 与 Motion 相同；所有 Action 起止分别等于相邻 Motion 时间 |
| 控制周期误差 | `max(abs(diff(t)-0.05)) = 9.950373858202965e-15 s` |
| 仿真时长 | 12.10 s |
| Reset | before-action 合计 21，during-action 合计 0 |
| 接触数据 | 有接触的观测 145 帧，grasped 145 帧；左右峰值法向力约 3.8678 / 3.9623 N |
| Actual Source XYZ | `[0.1700000018,-0.2700000107,0.8004999757] m` |
| Actual Target XYZ | `[0.1700000018,0.2700000107,0.8040000200] m` |
| Status / Episode Result | success / success |
| Success / Complete / Outcome Label Valid | true / true / true |
| Validation Result | verified=true |

采集时另用只读 Hook 捕获每次真正传给 env.step 的指令，以及每个 Observation 的 body xpos/xquat、按 jnt_dofadr 读取的 qvel、原生 mj_objectVelocity 和逐接触 mj_contactForce。与最终文件的全部 242 条 Action、243 帧物理标签逐值相等（按目标 dtype 转换后比较），并确认实际接触时存在非零力。Hook 不推进、不 forward、不修改物理状态。

`scripts/validate_episode.py outputs/hdf5_v3_smoke.hdf5` 已通过，读取全部 RGBD 数据块并检查 Fletcher32 和非有限值。

## 控制行为基线

修改前先将源代码快照保存到 `/tmp/autoarm_v3_baseline`，使用相同配置和种子真实采集 `/tmp/autoarm_v3_baseline_episode.hdf5`（v2），再使用 v3 采集。没有通过回填或转换原文件生成 v3。

| Skill | 基线步骤范围 | v3 步骤范围 | 步数 / 结果 |
| --- | --- | --- | --- |
| APPROACH | 0 → 30 | 0 → 30 | 30 / true |
| GRASP | 30 → 87 | 30 → 87 | 57 / true |
| LIFT | 87 → 112 | 87 → 112 | 25 / true |
| TRANSFER | 112 → 187 | 112 → 187 | 75 / true |
| LOWER | 187 → 210 | 187 → 210 | 23 / true |
| RELEASE | 210 → 242 | 210 → 242 | 32 / true |

对全部帧比较，以下均逐值相同，最大差异为 0：

- EEF Pose、Joint、Motion Timestamp、Image Timestamp。
- 所有原有 Physics State：qpos、qvel、ctrl、qacc_warmstart、qfrc_applied、xfrc_applied。
- External / Wrist 的全部原始 RGB 和 Depth。
- 控制步数、帧数、Skill 顺序、各 Skill 步数、最终抓取放置成功结果。

另有集成测试对相同任务分别设置 instruction=null 和显式原文，Action、EEF、qpos/qvel/ctrl 全部相同。

## 回放及误差来源

| 回放 | 结果 | 最大 EEF 位置误差 | 最大 Can 位置误差 |
| --- | --- | --- | --- |
| 修改前程序 + 原始 v2 基线 State Replay | complete，within tolerance | 0.8933218127 mm | v2 原接口不比较 Can |
| 新版 v3 State Replay | complete，within tolerance | 0.8933218127 mm | 0.8896949585 mm |
| 新版 v3 Action Replay | complete，within tolerance | 0 mm | 0 mm |

状态回放恢复的原始 qpos/qvel 在测试中逐值相同。State Replay 的上述派生位姿差异在修改前已有，而且基线与 v3 的最大 EEF 误差完全相等：原生 mj_step 的派生运动学缓存位于最后物理子步求解阶段；原有状态回放调用 forward 后重新按积分后的 qpos 计算运动学。采集保持原来的渲染 / 观测方式，没有增加 forward。该误差小于原有 2 mm 容差，不代表采集升级改变了控制。

Action Replay 的位置误差为 0，报告中的最大姿态角误差约 0.0271° 来自原回放比较代码对已存 float32 四元数使用混合精度归一化的数值误差，以同一个保存四元数逐帧自比较，可精确重现该 0.0271° 报告值；不是轨迹差异，没有为此改动原比较算法。

基线临时目录使用 assets 符号链接，原有模型签名规范化遗漏了该情形中的腕相机安装件路径。因此直接将这个临时目录采集文件放到当前源码环境回放时，模型保护按预期拒绝。已逐字检查 XML：仅安装件路径的符号链接写法不同，替换该路径后 XML 与资产摘要完全一致。基线回放使用原快照环境通过；没有关闭模型保护、没有修改历史模型签名逻辑。

## 兼容性和异常测试

| 项目 | 结果 / 证据 |
| --- | --- |
| HDF5 v1 Reader | 通过；Fixture 删除全部 v3 新字段，保留历史 Action 和 Reset |
| HDF5 v2 Reader | 通过；保留禁止混入 Action 的历史检查；真实修改前文件亦可读 |
| HDF5 v3 Reader | 通过；核心 Action 必需，F/N、类型、时序、GT、语言、声明开关均校验 |
| v1 State / Action Replay | 均通过真实 MuJoCo Fixture 测试 |
| v2 State Replay | 通过；v2 Action Replay 继续明确提示使用 state |
| v3 State / Action Replay | 均通过真实完整 Episode；碰撞末步和内部 Reset 也有集成覆盖 |
| 旧目录式 Physics / Action Replay | 原有测试通过，旧未记录事件的警告 / 版本保护保持 |

异常覆盖包括零 Action、Skill 失败、步数超限、KeyboardInterrupt、碰撞末步、实际积分后抛错、写入中断和回滚、错误时钟、缺 Action / GT、NaN/Inf、错误 Action Shape、坏四元数、八关节 DOF、假接触力防护、左右顺序、元数据关闭及后端不支持。

## 执行测试与运行环境

环境已有官方 MuJoCo 3.11.0、h5py 3.16.0、EGL；真实 RGBD、抓取、回放和双 Worker 均已执行。

独立执行：

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_hdf5_episode.py
# 46 passed
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_depth_capture.py
# 3 passed
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_physics_replay.py
# 8 passed
```

系统 ROS 的 pytest 自动插件依赖缺少 lark，直接运行系统 pytest 会在项目测试收集前失败；使用上述环境变量仅关闭无关插件，没有增加依赖。全量测试还遇到系统已安装 `tests` 包遮蔽本仓库测试目录的既有问题，使用下列启动方式选择本地 tests 命名空间：

```python
import sys, types, pytest
package = types.ModuleType('tests')
package.__path__ = ['tests']
sys.modules['tests'] = package
raise SystemExit(pytest.main(['-q']))
```

运行时同样设置 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1。**最终全量结果：213 passed，16 subtests passed（16.24 s）**。

双 Worker 实际采集：

```bash
python scripts/collect_batch.py --config configs/tcb710_realsense_fast.json \
  --out outputs/hdf5_v3_batch_smoke --episodes 2 --workers 2
```

`ep0100000.hdf5` 和 `ep0100001.hdf5` 均 success，分别 242 Action / 243 Observation；两份均运行完整 validate_episode 通过。目录中仅有两个 HDF5，无重复 JSON / 日志 / CSV。默认 24 Worker 的调度配置没有改变，本次没有额外启动 24 路压力测试。

最终全量检查：213 项测试通过、16 个 subtest 通过；`python -m compileall -q autoarm scripts` 通过。所有要求的真实仿真测试均已执行；24 Worker 满负载压力测试不在本次最小回归范围内。
