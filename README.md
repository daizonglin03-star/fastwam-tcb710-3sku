# FastWAM TCB710 3-SKU 仿真抓取项目

本仓库包含 FastWAM 在 MuJoCo 仿真环境中实现 **TCB710 三 SKU 自主抓取任务** 的完整源码、配置、文档、文本嵌入缓存与配套仿真器资产。

## 目录结构

- `FastWAM_native_tcb710/`：FastWAM 原生微调与三 SKU 闭环推理/网页演示项目
  - `src/`、`scripts/`、`third_party/`、`configs/`、`experiments/`、`tests/`、`docs/`
  - `data/text_embeds_cache/`：预计算好的三 SKU 任务指令 T5 文本嵌入缓存
  - `checkpoints/Wan-AI/`：Tokenizer 文件
  - `runs/three_sku_continuation_20261109/wrist384_53_prepared/`：`best17_step400` 所需归一化统计（`dataset_stats.json`）与数据清单
  - `runs/three_sku_continuation_20261109/wrist384_53_refine800/`：`best17_step400` 训练配置与历史评测摘要（17/18、0 碰撞、0 错抓）
- `mujoco_auto_arm_tcb710_v1_6_1 _codex_v4_codex/`：配套 MuJoCo 仿真环境源码、配置与 3D 资产（与 `FastWAM_native_tcb710` 保持同级目录）

## 权重文件放置说明（未随 Git 提交）

由于单文件超过 GitHub 100 MB 限制，以下 3 个推理必需的权重文件需从外部备份单独补齐到对应路径：

1. FastWAM 原发布底座（11.2 GiB）：
   `FastWAM_native_tcb710/checkpoints/fastwam_release/libero_uncond_2cam224.pt`
2. 视频/图像 VAE（1.31 GiB）：
   `FastWAM_native_tcb710/checkpoints/DiffSynth-Studio/Wan-Series-Converted-Safetensors/Wan2.2_VAE.safetensors`
3. 历史最佳三 SKU 微调权重 `best17_step400`（2.70 GiB）：
   `FastWAM_native_tcb710/runs/three_sku_continuation_20261109/wrist384_53_refine800/step_000400.pt`

## 快速启动

补齐上述 3 个权重文件后，在 `FastWAM_native_tcb710/` 目录下启动推理网页（默认加载 `best17_step400`）：

```bash
cd FastWAM_native_tcb710
FASTWAM_PYTHON=/path/to/fastwam/bin/python ./start_inference_web.sh
```

> 若 MuJoCo 仿真环境 Python 路径不同，请同步调整 `FastWAM_native_tcb710/scripts/tcb710_native_online.py` 中的 `SIM_PYTHON`。详细说明见 `FastWAM_native_tcb710/README_TCB710_NATIVE.md` 与 `FastWAM_native_tcb710/docs/TCB710_INFERENCE_WEB_ZH.md`。
