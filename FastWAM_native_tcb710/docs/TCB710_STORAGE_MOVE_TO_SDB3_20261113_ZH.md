# 服务器数据移动至 /dev/sdb3 · 2026-11-13

按用户要求，将服务器 `/fastwam_data/` 中除 `FastWAM_tcb705_cloth/` 外的现有内容移至 `/mnt/data-hdd/fastwam_data/`。移动于北京时间 **2026-11-13 18:23:29** 完成，原系统盘上的对应数据已删除。

文件逻辑大小合计 **330,873,490,791 字节**；删除原盘数据释放的分配块合计 **334,519,300,096 字节（约 334.5 GB / 311.5 GiB）**。文件清单包含约 177.5 万个条目，机械盘读取大量 PNG 小文件是主要耗时来源。

## 当前路径

| 继续使用的服务器路径 | 实际数据位置 |
|---|---|
| `/fastwam_data/FastWAM_native_tcb710/` | `/mnt/data-hdd/fastwam_data/FastWAM_native_tcb710/`，`/dev/sdb3` |
| `/fastwam_data/mujoco_auto_arm_tcb710_v1_6_1_codex_v4_codex/` | `/mnt/data-hdd/fastwam_data/mujoco_auto_arm_tcb710_v1_6_1_codex_v4_codex/`，`/dev/sdb3` |
| `/fastwam_data/FastWAM_tcb705_cloth/` | 原位置，`/dev/sda2` |

隐藏的 `.fastwam_storage_identity.json` 和 `.fastwam_storage_bench/` 也已移到新盘。迁移条目通过 bind mount 保持原路径，服务器 `/etc/fstab` 已记录挂载关系及 `/mnt/data-hdd` 依赖；挂载下方的占位目录/文件权限为 000。

由于布料目录继续留在原盘，`/fastwam_data` 根目录本身仍在系统盘。查看已迁移子目录的设备应使用 `findmnt -T /fastwam_data/FastWAM_native_tcb710`，其结果为 `/dev/sdb3`。新建其他顶层项目目录不会自动获得本次绑定关系。

## 核验结果

- rsync 全部传输通过逐文件传输校验，最终目录及元数据对比无差异；源文件在核验期间保持稳定。
- 服务器上的 12 份登记权重独立 SHA256 校验全部通过。另一份历史最佳权重位于工作站本地历史分支，未参与服务器移动；13 份登记模型的文件可用性核验全部通过。
- 工作站 `runs/`、`exports/`、配套仿真项目 `outputs/` 三条原路径均通过新建文件、fsync、服务器实际设备检查和读回校验，新文件设备均为 `/dev/sdb3`。
- 布料项目目录原设备号、inode 保持不变，目标盘没有该项目目录；原训练 runner 继续运行，共享 SSHFS 连接未重启。
- 用户表示推理网页暂不使用，两个 TCB710 网页服务已关闭，未在移动后自动恢复。
- 原盘临时保留目录 `/fastwam_data/.hdd_move_original_20261113/` 已删除，状态为 `complete`、`original_removal_pending=false`。

## 记录位置

服务器记录：`/mnt/data-hdd/.fastwam_migration_20261113/`。包括 `switch_state.json`、`removal_plan.json`、`registered_checkpoint_sha256.json`、`consumer_verification.json`、文件清单与传输日志。

工作站记录：`/home/yhn/.local/share/fastwam-storage/migration_to_sdb3_20261113/`。原存储配置和项目路径继续使用。
