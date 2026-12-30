# 数据生成方式修改：Action 归一化与时间对应关系

记录日期：2026-10-30（Asia/Shanghai）。

修改目录：`/home/yhn/Documents/dzl/code_git_wam/mujoco_auto_arm_tcb710_v1_6_1 _codex_v3 (副本 2)`。

当前阶段：两项修改已完成，相关验证共 79 项通过。

## 1. 范围与用户澄清

仅修改以下两点：

1. `/action` 使用明确的 Min-Max 归一化，不再把控制器的 `0.3` / `0.12` 执行增益称为数据归一化。
2. `action[t]` 对应 `state[t] -> state[t+1]` 这一真实控制区间，保持正确的动作语义与时间关系。

用户已明确：第二点**不是要求数学上的 `state[t+1] - state[t] == action[t]`**。旧记录中据此要求改成实测差分标签、改变 state/action 维度的内容作废。保留现有 8 维实测关节 state、7 维末端控制 action；不把 action 改为关节差分或末端实测位移。

不修改控制器、IK、运动轨迹、场景、相机、采集频率及任务逻辑。历史样本保持原样。

## 2. 已核实的现状

- `TCB710Env.step()` 对控制指令裁剪到 `[-1,1]`，位置和旋转执行增益分别为 `0.3`、`0.12`。这些数值属于控制器，不是基于数据的归一化参数。
- 旧 `/action` 原样保存实际下发的 7 维控制指令；其前六维表示末端参考目标增量，最后一维是夹爪目标指令。
- `AutoExecutor._step()` 在执行前记录起始时间，执行后记录观测；HDF5 已保留 `N+1` 帧观测和 `N` 条动作。
- 对 `outputs/fastwam_test.hdf5`、`outputs/hdf5_v3_smoke.hdf5` 的只读核查表明：`action_timestamp[t]` 与 `[motion_timestamp[t], motion_timestamp[t+1]]` 的最大绝对误差为 0。时间索引无需平移。
- 动作在一个控制周期内驱动参考目标；实际状态变化受 IK、伺服与接触影响。夹爪维仍表示目标指令。以上属于原有控制语义，符合用户对时间和动作语义的澄清。

## 3. 修改方案

### `/action`：统一范围的 Min-Max

采用环境 `action_spec` 的逐维上下界，归一化到 `[0,1]`：

```text
u_effective = clip(u_dispatched, action_min, action_max)
action = (u_effective - action_min) / (action_max - action_min)
u_effective = action_min + action * (action_max - action_min)
```

TCB710 的上下界为每维 `[-1,1]`，因此 `-1 -> 0`、`0 -> 0.5`、`1 -> 1`。所有 episode 共用控制接口范围，不逐 episode 拟合统计量，也不使用验证/测试样本拟合。常量动作维仍使用固定接口上下界，无除零问题。

在 `/action` 属性保存方法、上下界、输出范围、裁剪规则与时间对应关系；根属性及字段属性使用新的动作空间标识，明确区分历史原始指令与新 Min-Max 数据。

在 `/state/controller_action` 保存原始下发指令，仅供精确动作回放和既有导出接口使用；这能保留裁剪前指令，避免 float32 归一化再反变换引入的回放误差。该字段同样为 `N` 条，按 transition 对齐。

既有 `read_episode()` 和 LeRobot 导出接口恢复控制器指令语义，避免把 `[0,1]` 数据直接发给旧控制器，或改变既有训练/推理接口。LeRobot 后续仍使用既有训练集 Min-Max 处理器；不对 HDF5 存储归一化重复处理。

### 时间对应关系

- `action[t]` 必须来自在 `state[t]` 时刻下发、到 `state[t+1]` 时刻结束的同一条控制指令。
- 执行前增加起始时刻检查；保留执行后的区间与固定采样周期检查。
- 显式记录 `action[t] -> observation[t] to observation[t+1]` 的语义和两端时间戳。
- 末帧没有 action，不补虚假动作，不跨 episode 配对。

## 4. 验收

- [x] Min-Max 边界、零指令、裁剪及反变换正确，常量动作维与零动作 episode 有效。
- [x] 连续不同指令与相邻观测逐步配对，无前后错位。
- [x] 归一化元数据或动作值不匹配时拒绝读取。
- [x] 新旧文件读取、动作/状态回放及既有 LeRobot 导出兼容。
- [x] 记录验证结果与实际修改文件。

验证命令与结果：

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_action_normalization.py tests/test_fastwam_adapter.py
# 14 passed
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_hdf5_episode.py
# 53 passed
MUJOCO_GL=egl PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_depth_capture.py tests/test_collect_fastwam_batch.py
# 12 passed
```

测试使用真实 MuJoCo 物理；HDF5 主测试固定 RGB 图像以隔离渲染，深度测试使用真实 RGB-D 渲染。测试时禁用系统 ROS pytest 插件自动加载，因为其缺少 `lark`；没有修改项目依赖或系统环境。

连续不同动作的实测测试文件包含 2 条动作、3 帧观测；动作两端时间与相邻观测时间最大误差为 **0 s**。写盘范围为 `[0,1]`，Min-Max 反变换相对有效控制指令的最大绝对误差为 **4.668254405260086e-08**（float32，验收容差 `6e-8`）。原始夹爪指令 `1.5` 在 `/action` 中为 `1.0`，在 `/state/controller_action` 中仍为 `1.5`，与控制器既有裁剪行为一致。回放使用保存的原始指令，无归一化往返损失。

实际修改文件：

- `autoarm/action_normalization.py`：新增统一 Min-Max 编解码及存储一致性检查。
- `autoarm/hdf5_episode.py`：归一化写盘、参数/动作语义元数据、执行前时间检查及回放兼容读取。
- `autoarm/fastwam_adapter.py`：新存储格式恢复控制指令，保持既有训练导出行为。
- `tests/test_action_normalization.py`、`tests/test_hdf5_episode.py`、`tests/test_fastwam_adapter.py`：仅覆盖本次两项修改及必要兼容性。
- 本需求与验收记录。
