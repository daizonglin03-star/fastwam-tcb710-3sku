# 2026-11-11 用户指定旧数据清理

用户明确要求：删除列出的旧数据，前提是不影响网页历史最佳权重。清理于北京时间 2026-11-11 16:46 完成。

删除文件的分配块合计 **507,737,931,776 字节，约 507.7 GB / 472.9 GiB**。本地文件系统可用空间由约 0.52 GB 增至约 508.32 GB；可用空间变化还可能包含同期其他进程的写入或释放。

操作直接针对本地历史数据本体 `.runs_local_before_remote_20261109/`，没有通过合并挂载制造隐藏标记，也没有卸载、重启存储服务或启动 GPU 推理。

## 删除范围

以下 10 个旧数据目录已删除：

- `three_sku_joint_v2`
- `three_sku_native_collection_v1`
- `native_steady196_raw`
- `native_recovery_round1`
- `native_recovery_round2`
- `native_recovery_round3`
- `native_recovery_round4`
- `native_smallstep100_raw`
- `three_sku_p2_20261108`
- `three_sku_source_layout_v4`

另删除 `native_steady196_r10/` 中已淘汰的 `step_001000.pt.zst`、`step_003000.pt.zst`、`step_002500.pt`。该目录中的训练和评测记录保留；两份归档说明已标记 `restoration_available=false`。

`native_smallstep100_r11/` 的最终训练权重、`checkpoints/tcb710_native_r11/` 的完整部署权重、配套统计、验收和导出复核记录均保留。删除其原始 100 条示范不影响现有权重推理，但历史训练无法完整重跑。

## 保留与核验

- 网页登记的 13 份权重和对应归一化配置均保留，删除前后实时 `/api/models` 返回的登记与可用性完全一致，13 份均为 `available=true`。
- 历史最佳 `wrist384_53_refine800/step_000400.pt` 删除前后均重新读取完整文件计算 SHA256，结果均为 `9b48b51025706412f7ccd06e421bc4f175c4672b3ff173bdb3d4fcb7b8b9e18c`，与网页登记一致。
- 基础模型和最终 r11 训练权重的完整 SHA256 删除前后一致。
- 当前 53 条课程训练轨迹、72 条验证轨迹、19 份专家纠正来源、专家图像缓存，以及保持监督引用的图像和权重均不在删除范围内。
- 保护清单共 2,791 个文件，删除前后设备号、inode、大小和修改时间一致；其中 281 个文件另作 SHA256 比对。核验覆盖当前数据清单、模型、脚本、配置与文本缓存。没有运行新的 GPU 任务，也没有将文件核验表述为新一轮推理实测。

## 清理凭证与恢复限制

机读记录在 `runs/storage_cleanup_user_requested_20261111/`：

- `plan.json`：授权、精确删除范围和空间统计。
- `deletion_inventory.jsonl`：逐文件路径、类型、大小、分配块、inode 和修改时间。
- `protected_files.json`、`protected_sha256.json`：保护清单及校验值。
- `web_models_before.json`、`web_models_after.json`：实时网页权重可用性核验。
- `result.json`：删除结果。
- `retired_experiment_metadata.tar.gz`：旧实验的 JSON、配置、代码、日志等小文件归档。
- `cleanup_script.py`：本次执行脚本。

**小文件归档不包含原始数据和被删除权重，不是完整备份。此次删除的原始轨迹和过程权重不可恢复。** 旧文档、旧训练配置和历史 manifest 中仍可能记录已退役路径；它们仅作为历史证据，不能据此认定原始文件仍存在。当前三 SKU 课程及网页最佳模型的依赖保持可用。
