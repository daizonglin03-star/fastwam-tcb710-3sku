# FastWAM 服务器存储接入 · 2026-11-09

**2026-11-13 更新：**服务器上除 `FastWAM_tcb705_cloth/` 外的现有数据已移动至 `/dev/sdb3` 的 `/mnt/data-hdd/fastwam_data/`，对应原盘文件已删除，释放约 334.5 GB。原服务器路径通过持久 bind mount 保持可用，布料项目保留原盘；详见 [移动记录](TCB710_STORAGE_MOVE_TO_SDB3_20261113_ZH.md)。

已接通 `ubuntu@192.168.110.26:/fastwam_data`，接入时可用约 **1,626 GiB（1.59 TiB）**。仿真和训练继续在当前工作站执行；新数据、图片、视频、导出文件和模型检查点通过 SSH 写到服务器，并从同一路径读取。

原有项目路径可以继续使用：

| 原路径 | 服务器上的新增文件位置 |
|---|---|
| FastWAM 项目 `runs/` | `/fastwam_data/FastWAM_native_tcb710/runs/` |
| FastWAM 项目 `exports/` | `/fastwam_data/FastWAM_native_tcb710/exports/` |
| 数据生成项目 `outputs/` | `/fastwam_data/mujoco_auto_arm_tcb710_v1_6_1_codex_v4_codex/outputs/` |

服务器原目录直接挂在 `/home/yhn/mnt/fastwam_data`。项目的三个输出目录采用合并视图：现有本地文件可读，新增文件及通过路径重新打开的文件修改写入服务器。因此已有 manifest、绝对路径、原脚本的项目根目录推导和权重 SHA 保持可用，无需复制约 929 GiB 的历史 `runs/`。

本地原始目录已原地改名保存，没有删除，也没有批量搬到服务器：

- FastWAM：`.runs_local_before_remote_20261109/`
- FastWAM：`.exports_local_before_remote_20261109/`
- 数据生成项目：`.outputs_local_before_remote_20261109/`

这些目录是历史数据本体，**不可作为临时缓存删除**。合并视图中删除历史文件只会隐藏它，不能据此认定已经释放本地磁盘；后续若确需清理本地历史数据，必须按原始目录核查依赖和真实占用。新增服务器文件可按原项目路径正常删除。

使用独立且仅允许 SFTP 的 SSH 密钥，没有把服务器密码写入配置、脚本或日志。密钥保存在用户 SSH 目录，配置位于 `/home/yhn/.config/fastwam/storage.json`，挂载管理器位于 `/home/yhn/.local/lib/fastwam-storage/manage.py`。SSHFS、unionfs 和所需库以 Ubuntu 软件包形式安装在用户目录，不改系统 Python 或训练环境。

已启用用户登录自动挂载，以及 SSH 断线重连：

```bash
/home/yhn/.local/bin/fastwam-storage status
systemctl --user status fastwam-storage.service
```

若登录后需要重新连接，执行：

```bash
systemctl --user start fastwam-storage.service
# 已挂载时 start 为幂等操作；修复失效挂载时先确认没有训练/采集在写入。
/home/yhn/.local/bin/fastwam-storage start
```

正常卸载命令为 `systemctl --user stop fastwam-storage.service`。它不会强制或延迟卸载正在使用的文件系统。挂载下方的空目录设为 mode000，且本地历史分支在合并视图中为只读，避免挂载退出后新数据静默写回本地磁盘。

已完成的验证：

- 三个真实输出目录创建的新文件均出现在服务器分支，本地历史目录没有对应新增文件。
- HDF5 默认文件锁、gzip、扩展数据集、flush 和重新打开读写通过。
- PyTorch 保存、原子替换及 `torch.load(..., mmap=True)` 通过。
- 原最佳权重 SHA 保持 `9b48b51025706412f7ccd06e421bc4f175c4672b3ff173bdb3d4fcb7b8b9e18c`，旧 HDF5 可沿原 manifest 读取。
- 自动挂载服务重新启动后，三个视图恢复正常。
- 64 MiB 文件写入并 fsync 约 60 MiB/s；读取约 94 MiB/s，读取可能含缓存，不能直接当作训练吞吐率。

证据保存在 `runs/three_sku_continuation_20261109/remote_storage_setup_20261109/` 和 `/home/yhn/.local/share/fastwam-storage/`。

用户已明确要求继续。2026-11-09 17:53 检查挂载和原 PID 后，已依次恢复资源子进程与主 runner。4 步资源/梯度/冻结审核通过（峰值 12.76027 GiB），正式 15,367 参数候选从原17重载开始，新日志和检查点写到服务器。原暂停及恢复时间记录在 `user_requested_pause_20261109.json` 和 `execution_status.json`。不要重复启动 GPU 任务。

暂停前已打开的小日志仍指向原本地 inode，直至相应进程关闭；恢复后新建的检查点和任务文件使用服务器视图。此前 500M 四起点候选在完整 200 步检查得到 4/18、2 次碰撞后主动早停，已保留审核和权重，没有 400 步成绩。当前最佳仍为原17候选，开发60/正式300尚未执行。


已追加隔离的小文件缓存测试：80个32KiB文件，写入/哈希校验/删除两轮，活动合并视图平均3.0224秒，候选短元数据缓存合并视图0.3392秒。所有文件SHA及同客户端原子rename验证通过。这是合成测试、没有fsync，且与活动实验共享服务器，不能当作端到端仿真提速比例。

2026-11-09 18:57，在head候选完整18及预测审核结束、检查无活动输出writer后，已安装短元数据缓存配置并正常重启服务，没有强制或延迟卸载。三个映射及服务器identity恢复正常；旧最佳权重SHA、旧manifest/HDF5/RGB、新HDF5锁/扩展/flush与torch mmap已重新验证通过，新文件仍只写服务器。相同权重/任务/噪声的完整复跑正在验证；结果见 `remote_storage_setup_20261109/cache_head200_matched_case0.audit.json`。备份和安装凭证在 `storage_metadata_cache_staging/`；隔离性能证据见 `remote_storage_setup_20261109/small_file_cache_benchmark.json`，一致性证据见 `isolated_cache_coherence_audit.json`。


同任务缓存复跑首次获得成功、零事件，93.7→21.7秒，但完整日志/RGB逐值审核失败（437→457步，前64动作和state相同，早期少量RGB哈希有差异，第65动作分化）。目前不能据此声称全程等价或将差异归因缓存。已恢复原元数据配置并启动同权重/同任务重复对照；保留失败审核与first-divergence分析。当前挂载采用原选项，数据仍在服务器。


当前状态（19:06）：原缓存重复对照也成功零事件，443步/80.675秒，但同样未逐值复现历史轨迹；差异从第209个动作开始。两次严格完整轨迹审核失败均保留。96张双次覆写PNG的压缩字节与解码像素跨进程核对全部通过。当前使用原缓存选项；短缓存的单任务性能收益已有观察，但重新启用及渲染重复性分析待下一步处理。服务器存储本身继续正常使用，新增17条纠正采集尚未启动。


## 继续实验后的状态更新

19:15确认实验输出writer关闭后，已正常重启服务并重新启用短元数据缓存（dir_cache=yes，attr/entry/negative_timeout=2秒）。记录见`runs/three_sku_continuation_20261109/storage_metadata_cache_staging/reenabled_after_control_review.json`。两个历史完整轨迹严格重复审核均为false，继续保留；文件字节及PNG像素一致性审核通过。随后新增完整纠正轨迹与训练检查点继续直接写远端，历史数据未删除。
