# 第二、第三个 SKU 各 100 条原生示范采集

日期：2026-11-04。第二件 `wznnhz_box` 和第三件 `ylcnn_box` 已各完成 100 条完整抓取入篮专家示范，分别为 80 条训练、20 条验证。首批各 10 条保留，再各补采 90 条；两个批次均预先固定训练/验证划分，没有重复采集首批布局。

| SKU | 训练 | 验证 | 不同目标初始位置 | 左/中/右位置条数 | 实际控制动作 | 原始数据 |
| --- | --- | --- | --- | --- | --- | --- |
| `wznnhz_box` | 80 | 20 | 100 | 34 / 33 / 33 | 44,874 | 38.86 GiB |
| `ylcnn_box` | 80 | 20 | 100 | 33 / 32 / 35 | 42,981 | 37.02 GiB |

合计 **200 条、87,855 个控制动作、约 75.88 GiB 原始 HDF5**。这些结果属于专家数据采集，尚未进行学习策略的联合训练或成功率验收。

## 数据规格与位置设计

沿用第一件最后一轮成功示范的记录规格：20 Hz、双相机原生 640×480 RGB、实测机器人状态、真实原始控制动作、完整 MuJoCo 物理状态和控制器重置事件；不记录深度。专家继续使用 7.2 mm 参考增量上限、3 mm 到位容差、speed_scale=0.1。训练用 7 维末端目标和 8 维状态由原契约读取器从原始记录还原。

场景采用经过试采的并列位置，从第一件原位置向机械臂一侧延伸，相邻中心约 120 mm。三个名义位置为 `(0.17,-0.27)`、`(0.100251,-0.172352)`、`(0.030503,-0.074704)` m；每个 SKU 都在三个位置出现，每件独立加入 XY 各 ±20 mm 扰动，同时检查物品轮廓净间距。

同一布局的两个目标分支先后从同一物理初态运行，目标由对应 prompt 指定；同组分支整体划入训练或验证。新增的每个 SKU 在三个位置各有 30 条，与首批合并形成上表覆盖。不同任务分支、布局和批次的编号独立，最终清单没有同文件重复或训练验证布局交叉。

每个 HDF5 的 `task` 保存目标 SKU、对应 `instruction` 和完整模板 `prompt`：

```text
Pick up the wznnhz_box carton and place it in the target bin.
Pick up the ylcnn_box carton and place it in the target bin.
```

prompt 指定物品身份，不包含目标坐标。同一 SKU 在不同位置使用相同身份指令。篮内示范落点独立加入 ±15 mm 小扰动，不给 SKU 绑定固定放置位置；验收依据释放后实际稳定在篮内。

## 质量与独立审核

| 指标 | 第二件 | 第三件 |
| --- | --- | --- |
| 完整通过的专家示范 | 100/100 | 100/100 |
| 全批次最大控制参考领先实测末端 | 13.53 mm | 14.13 mm |
| 最少实际抬升 | 141.79 mm | 141.69 mm |
| 最少松爪后稳定入篮记录 | 53 步 | 47 步 |

每条均检查原生数据结构、动作与观测时序、双相机动态、目标实体/尺寸映射、prompt 配对、实际双指抓持、抬升、松爪后静止，以及其他物品未被抬起。独立复核重新检查源代码快照哈希、原始文件 SHA256、实际初始布局、训练验证隔离、最终包围盒位于篮内支撑区域、末尾线/角速度。

采集 worker 显式把已有单目标专家的 `Can` 兼容角色映射到所选 SKU 的实际 body、自由关节和碰撞体，并记录映射；没有替换物品外观、物理实体或官方 FastWAM 模型。首批预检中不符合可达性或跟踪质量的试采仍保留在独立目录，不在这 200 条清单中，详见[首批试采报告](TCB710_SKU_COLLECTION_V1.md)。

## 数据入口与样例

- [统一数据清单：200 条及逐文件哈希](../runs/three_sku_native_collection_v1/dataset_100_per_sku/dataset_manifest.json)
- [全量独立审核结果](../runs/three_sku_native_collection_v1/dataset_100_per_sku/final_audit.json)
- [训练清单：160 条](../runs/three_sku_native_collection_v1/dataset_100_per_sku/train_episodes.json)
- [验证清单：40 条](../runs/three_sku_native_collection_v1/dataset_100_per_sku/validation_episodes.json)
- [第二件三个位置的抓取入篮对比](../runs/three_sku_native_collection_v1/full_scale_preview/wznnhz_box_three_positions.png)
- [第三件三个位置的抓取入篮对比](../runs/three_sku_native_collection_v1/full_scale_preview/ylcnn_box_three_positions.png)
- [第二件完整双相机视频](../runs/three_sku_native_collection_v1/batch_10_per_sku/preview/wznnhz_box_dual_camera.mp4)
- [第三件完整双相机视频](../runs/three_sku_native_collection_v1/batch_10_per_sku/preview/ylcnn_box_dual_camera.mp4)

原始 HDF5 分别保存在 `runs/three_sku_native_collection_v1/batch_10_per_sku/episodes/` 和 `runs/three_sku_native_collection_v1/batch_extension90_per_sku/episodes/`。统一清单引用这两个目录，没有额外复制原始图像数据。每个批次保存冻结计划、逐条请求、日志和采集时源码快照，便于严格版本复核与物理回放。

新增批次配置为 [tcb710_sku_collection_extension90.json](../configs/experiments/tcb710_sku_collection_extension90.json)，对应采集和合并入口为 [tcb710_collect_skus.py](../scripts/tcb710_collect_skus.py) 与 [tcb710_merge_sku_batches.py](../scripts/tcb710_merge_sku_batches.py)。批次拒绝覆盖既有原始文件。

## 接入后续训练

当前 100 条/目标是已完成的数据采集规模。现有旧训练器仍使用固定第一件文本；联合训练前需按任务读取/缓存正确文本并导出多指令数据，同时为第一件补充匹配的交换位置示范并均衡采样。连续三件任务需要另采同一会话中篮内已有物品、机器人从上一件结束状态继续出发的示范。

后续路线见 [三 SKU 实验方案](TCB710_THREE_SKU_EXPERIMENT_PLAN.md)。
