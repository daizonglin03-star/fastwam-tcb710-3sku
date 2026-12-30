# 第二、第三个 SKU 首批原生数据采集

日期：2026-11-04。沿用第一件已验证的原始记录规格，已实际完成第二件 `wznnhz_box` 与第三件 `ylcnn_box` 各 10 条抓取入篮专家示范。每个目标预先分配 8 条训练、2 条验证，主批次 20/20 完整完成并通过质量检查。此次没有训练或评估学习策略，专家采集成功不能作为模型成功率。

后续已各补采 90 条，当前累计每个 SKU 100 条（80 训练、20 验证），以[完整规模采集报告](TCB710_SKU_COLLECTION_100.md)和统一清单为准。本页保留首批及可达性预检历史。

| 目标 | 训练/验证 | 不同初始位置 | 实际控制动作 | 每条动作数 | 最大目标领先实测末端 | 最少松爪后稳定步数 |
| --- | --- | --- | --- | --- | --- | --- |
| `wznnhz_box` | 8 / 2 | 10，覆盖左/中/右 | 4,517 | 398–500 | 12.18 mm | 53 |
| `ylcnn_box` | 8 / 2 | 10，覆盖左/中/右 | 4,239 | 382–481 | 13.16 mm | 48 |

全部示范出现真实双指抓持，目标至少抬升约 141.7 mm，随后释放并稳定位于篮内；其他物品没有被抬起。全部保留 20 Hz、双相机原生 640×480 RGB、8 维实测机器人状态所需原始字段、原始控制动作和完整物理状态。离线专家继续使用已有 7.2 mm 参考增量上限、3 mm 到位容差、speed_scale=0.1，不记录深度，与最后一轮第一件原生示范一致。

HDF5 中仍保留原控制器动作，训练用 7 维世界系末端目标通过原动作契约读取器还原；不是把物体位置当成动作标签。所有文件均通过原生结构、数值、动作与观测时序验证；完整原始数据共约 **7.56 GiB**。

## 位置、prompt 与入篮要求

默认并列位置已根据试采调整为沿相机画面水平方向、从第一件原位置向机械臂一侧延伸，相邻中心约 120 mm：

| 位置 | 世界 XY，m |
| --- | --- |
| 左 | `(0.170000,-0.270000)` |
| 中 | `(0.100251,-0.172352)` |
| 右 | `(0.030503,-0.074704)` |

三个 SKU 在这些位置间交换，每件独立加入 XY 各 ±20 mm 扰动，同时检查轮廓净间距至少 30 mm。不同独立 episode 从预定的新布局开始；同一布局的两个目标分支具有逐值相同的物理初态，双相机初始画面一致，用于后续检验指令选择。图像复核中一组腕部画面的一个通道值相差 1 灰度级，其余配对画面逐值相同，审核记录该差异，没有改写图像。同组分支整体划入训练或验证，未把同一布局拆到两侧。

每个文件的 `task` 属性保存 `target_sku`、`instruction` 与完整 `prompt`。例如：

```text
Pick up the wznnhz_box carton and place it in the target bin.
Pick up the ylcnn_box carton and place it in the target bin.
```

完整 prompt 使用原官方模板 `A video recorded from a robot's point of view executing the following instruction: ...`，不包含目标坐标。每个 SKU 在不同位置使用相同身份指令，让视觉输入提供位置。

专家放置目标在篮内中心附近加入 ±15 mm 扰动，两件使用相同的放置规则，不绑定 SKU 专属落点。评分检查实际释放、静止和篮内几何包含，不检查与专家目标坐标的精确误差。当前为独立单件示范，连续三件任务及篮内已有物品状态尚未采集。

## 采集适配及试采结论

已有专家和记录器使用 `Can` 作为首个任务物体的兼容名称。新增采集 worker 显式将这一任务角色映射到所选 SKU 的实际 body、关节、碰撞体和尺寸，因此接触判定、抓取高度、碰撞保护、释放速度检查和任务结果均针对当前目标。物品实体和外观没有被替换；`collection_registry_json` 和每件的 `objects/<sku>/pose` 保留实体映射与运动证据。

这一角色适配仅用于离线专家采集，尚未改造在线模型推理入口。没有改动官方 FastWAM 网络，也没有使用学习策略生成本次示范。

原先以第一件居中、相邻 150 mm 的对称位置在远端暴露接近失败或 75–77 mm 跟踪差。六条早期试采文件及日志保留在主批次目录的上一级，没有混入本次训练/验证清单。改为向机械臂一侧收拢后，主批次全部通过，最大跟踪差降至约 12–13 mm。

原记录器的缓存 body 位姿与完整积分 qpos 位姿存在约一个物理子步造成的微小差异。worker 保留两类原始证据，并记录其差异；没有用 qpos 衍生字段覆盖原遥测流。首轮两条中间位置试采在过严的注解一致性断言处退出，HDF5 已完整结束并经过独立复核；这两条也仅保留为试采，不计入主批次 20 条。

## 文件、复核与复现

- [主批次结果与逐条物理检查](../runs/three_sku_native_collection_v1/batch_10_per_sku/batch_summary.json)
- [独立审核、逐文件 SHA256 与几何检查](../runs/three_sku_native_collection_v1/batch_10_per_sku/final_audit.json)
- [16 条训练示范清单](../runs/three_sku_native_collection_v1/batch_10_per_sku/train_episodes.json)
- [4 条验证示范清单](../runs/three_sku_native_collection_v1/batch_10_per_sku/validation_episodes.json)
- [第二件完整双相机样例视频](../runs/three_sku_native_collection_v1/batch_10_per_sku/preview/wznnhz_box_dual_camera.mp4)
- [第三件完整双相机样例视频](../runs/three_sku_native_collection_v1/batch_10_per_sku/preview/ylcnn_box_dual_camera.mp4)
- [冻结采集计划](../runs/three_sku_native_collection_v1/batch_10_per_sku/batch_plan.json)与[采集时源码快照](../runs/three_sku_native_collection_v1/batch_10_per_sku/source_snapshot/manifest.json)
- [本批次采集规格](../configs/experiments/tcb710_sku_collection_v1.json)、[采集入口](../scripts/tcb710_collect_skus.py)、[单条 worker](../scripts/tcb710_sku_expert_worker.py)与[独立审核器](../scripts/tcb710_sku_dataset_audit.py)

独立审核确认目标实体/文字配对、初始位置、train/validation 布局隔离、最终包围盒位于篮内支撑区域，以及末尾 20 步线/角速度。两段样例视频经帧数复核，包含初始观测和每步控制后的观测。场景几何与相机相关现有测试 5 项通过。

所有 HDF5 包含完整物理状态及模型签名。采集后为使新建仿真也使用同样的并列位置，更新了默认 `product_assets.py`；原采集源码保存在快照中。严格物理回放需使用记录对应的源码快照与配置，不能拿更新后的默认 XML 冒充原模型签名。

例如可独立重新审核现有批次：

```bash
/home/yhn/miniforge3/envs/tcb710_sim/bin/python scripts/tcb710_sku_dataset_audit.py \
  --batch runs/three_sku_native_collection_v1/batch_10_per_sku
```

采集入口默认拒绝覆盖已有批次。扩大数量时先冻结新的分组布局计划并避免重复采集已有组；不同批次合并时仍按原 group/split 关系审核。

## 当前规模与下一步

第一件最后一轮是 100 条（80/20）；本次采样规格一致，数量是每个新 SKU 10 条（8/2）的首批。开始时磁盘只剩约 21.5 GiB，两个完整 100 条原始数据集预计需要约 80 GiB，因此先完成可审核的小批次；采集与预检后剩余约 11.6 GiB。要扩大到原来的规模，需先落实额外存储。

这些原始 HDF5 已绑定正确 prompt；现有 `tcb710_native_data.py` 的旧训练路径仍固定第一件文本，新数据尚未导入该训练器。进入联合训练前，需完成逐任务文本读取/缓存与多指令导出，并为第一件补充匹配的交换位置示范，均衡三个 SKU 的采样。当前数据可以验证采集链路和启动小规模多任务实验，不能据此认定已达到位置泛化或连续三件成功率目标。
