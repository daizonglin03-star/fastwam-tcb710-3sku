# 三 SKU 推理网页：一键启动与权重登记

## 启动

在项目根目录执行：

```bash
./start_inference_web.sh
```

默认地址为 <http://127.0.0.1:8876/>。脚本启动后台网页服务并尝试打开本机浏览器；重复运行会复用同一个服务，关闭启动终端后服务仍保留。没有图形桌面时直接打开打印出的地址。

从任何目录也可执行完整路径：

```bash
/home/yhn/Documents/dzl/code_git_wam/FastWAM_native_tcb710/start_inference_web.sh
```

可选参数：

```bash
./start_inference_web.sh --no-open       # 只启动服务，打印地址
./start_inference_web.sh --port 8877     # 第一次启动时使用其他端口
```

默认使用 `/home/yhn/miniforge3/envs/fastwam/bin/python`。其他环境可通过 `FASTWAM_PYTHON=/path/to/python ./start_inference_web.sh` 指定。需要该环境原有的 FastWAM/MuJoCo 依赖，以及 `ffmpeg`、`ffprobe`、`nvidia-smi`。服务仅监听本机 `127.0.0.1`。

## 页面操作

1. 选择权重。下方显示该权重使用的数据、训练方法、历史完整评测、权重路径、SHA256及训练配置来源。
2. 选择原评测的六个已见训练布局之一，选择黄绿/红色/蓝白SKU或三项依次测试，点击“执行指令”。三项依次测试时，每项都会重置场景。
3. 查看外部/腕部相机画面、实际传入模型的英语指令和播放时间。画面缓冲后按20帧/秒顺序播放；同时显示已计算步数。计算或传输跟不上时等待缓冲，不跳过中间帧；三项测试的画面按任务顺序播放。
4. 浏览所选权重的全部历史评测录像及独立演示记录。成功、碰撞、错抓和超时均保留；完成的新演示自动进入对应权重的记录。
5. “停止本次推理”中断当前任务并保留已加载模型；停止模型加载时会退出模型进程。“释放模型与显存”在任务停止或结束后退出模型进程，供后续训练或其他应用使用。

启动网页只运行HTTP服务。2026-11-11起，首次执行才加载模型，任务结束后保留单个已加载模型及其GPU占用；同一权重的不同指令、布局均复用它，切换权重时先卸载旧模型再加载新模型。页面显示当前已加载权重。无需继续演示时点击“释放模型与显存”；关闭浏览器标签页不会自动卸载模型。停止网页服务也会结束其模型进程。网页既不恢复训练，也不创建训练任务；GPU存在正在运行的其他实验时会拒绝启动推理。

画面播放使用真实仿真帧和固定20 Hz时间基准，独立于16动作一组的模型执行节奏。双相机使用同一任务/场景/帧号，经过有界预取后同步绘制；初始缓冲16帧。计算或网络不足20帧/秒时会暂停等帧，因此播放可能落后于实际计算，页面分别显示播放时间与已计算步数。网页隐藏期间暂停画面播放，返回后继续顺序播放。

工具代码使用 `scripts/fastwam_inference_web.py`、`scripts/fastwam_web_runtime.py` 和 `scripts/web/fastwam_inference_player.js`，避免进入原实验的 `tcb710_native_*.py` / `tcb710_sku_*.py` 冻结源码集合。每次推理继续保留原动作/评分审核和科学源码核对，未改模型、动作执行范围或物理参数。

## 初始登记内容

共13份已保留权重，默认选择历史最好权重：

| 分支 | 可选更新步 | 使用数据与方法 | 完整历史成绩 |
|---|---|---|---|
| wrist384_53_refine800 | 400 | 53条训练轨迹；原cached-action目标，动作/文本分支及少量视觉参数续训 | 17/18，0碰撞、0错抓 |
| expert19_action4_shared_input_noise | 10、25、50、100 | 19份专家来源526观测+B50保持893观测；有效共享观测/噪声三prompt监督，配对/完整路径50/50 | 11、16、15、10 /18 |
| expert19_jointkv3_shared_input_noise | 10、25、50、100 | 相同有效监督与保持数据；额外微调原视觉27–29层K/V | 15、11、14、10 /18 |
| expert19_action4_ratio25 | 10、25、50、100 | 原动作微调范围；配对/完整路径更新比改为25/75 | 12、15、13、11 /18；100步按既定规则止损 |

逐权重的碰撞、错抓和来源在页面与配置中分别显示。19份专家来源覆盖14个布局目标任务；保持数据的原缓存总数1006，其中893条属于实际B50保持采样，另外113条其他教师数据被排除。配对/视觉/25:75三个分支均独立从B50初始化，不能理解为直接从历史17/18权重一路训练得到。

25/75分支已按用户指令恢复并完成100步完整18项评测：11/18成功、2碰撞、0错抓，黄绿/红/蓝白分别4/6、4/6、3/6。依据登记的“100步成功≤13则止损”规则，未执行第101–200步；100步完整评测及全部视频已加入权重目录。

17/18是目前已记录的最好单轮已见训练布局闭环成绩。它未通过开发60/正式300验收，不能据此宣称随机位置/朝向泛化成功率。此前旧网页同权重三指令独立演示2/3也已接入，可在历史最好权重的独立演示记录中查看。

## 新增或修改权重

编辑 `configs/tcb710_inference_models.json` 的 `models` 数组，复制现有条目，修改后点击页面“刷新权重目录”。无需改Python代码或重启服务。相同网页中的推理使用共同布局/种子与原成功门槛；不同分支的训练差异须如实写进说明。

每个条目至少填写：

```json
{
  "id": "my_model_step200",
  "label": "新实验 · 第200步",
  "checkpoint": "runs/实验目录/train/step_000200.pt",
  "sha256": "填写该权重完整文件的64位SHA256",
  "prepared": "runs/对应的prepared目录",
  "data_short": "数据概述",
  "data": "训练数据来源、规模、专家或保持数据以及验证数据的使用情况",
  "method_short": "方法概述",
  "method": "初始化来源、微调范围、目标、学习率与采样方法",
  "notes": "适用范围和评测限制",
  "training_config": "runs/实验目录/train/run_config.json",
  "evaluation": null,
  "evaluation_scope": "完整评测尚未完成",
  "score": null
}
```

路径相对于项目根目录，也可填写本项目内的绝对路径。当前加载器支持本项目 `runs` 下的原生部分参数权重（`fastwam_tcb710_native_v1`）；它依赖原发布底座、对应prepared目录与当前原模型源码。加载时核验完整权重SHA256、prepared路径、归一化统计SHA及保存参数逐值一致性，防止权重与统计混用。缺失的权重会在下拉菜单中禁用。

有完整原始评测时，将 `evaluation` 指向该权重的 `benchmark_summary.json`；成绩由该原始记录读取。未完成的评测使用 `null`。请勿把其他权重的结果或部分任务结果填为完整成绩。只有事先核验过的浏览器播放索引才填写可选 `playback_index`；一般新增权重不需要它，网页会按需转换原录像。

可检查文件是否齐全：

```bash
/home/yhn/miniforge3/envs/fastwam/bin/python \
  scripts/fastwam_inference_web.py check
```

也可脱离网页执行相同推理流程：

```bash
PYTHONPATH=src /home/yhn/miniforge3/envs/fastwam/bin/python \
  scripts/fastwam_inference_web.py run \
  --model best17_step400 --layout layout1 --sku wtnmc_box
```

## 此次推理执行方案与结果留存

请求固定保存在 `configs/tcb710_inference_requests.json`，来自原17/18完整评测的18份 `scene_request.json`。六个布局分别保留真实任务文本、三物体初始位置/朝向、布局指纹及原动作种子；不搜索有利种子。

推理维持当前双RGB/state8/真实任务文本输入、BF16原网络、20步FP32去噪积分、每次重规划单份新Gaussian、执行16步、任务上限800步，以及原40mm抬升和连续20步篮内稳定释放等物理评分条件。真值物体状态用于初始化和评分。启动脚本不修改科学模型、训练器、控制适配器或评分规则。

为与暂停训练保留的显存共存，沿用已完成演示的加载方法：CPU加载原参数，原视觉24–29块在计算时复制到GPU、计算后回CPU，其余模块驻留GPU。参数数值和BF16类型核验通过；尚未完成与全GPU驻留方式同观测预测的逐值对照，演示结果独立记录，不能将与历史差异唯一归因于某个因素，也不比较两种加载方式的耗时。

结果根目录为：

```text
runs/three_sku_continuation_20261109/inference_web/
  server.json、server.log       网页服务地址/PID和日志
  model_runtime.json           当前模型进程、已加载权重和加载代数
  resident.log                 常驻模型服务日志
  current.json                 当前演示索引
  sessions/<时间_权重ID>/
    plan.json                  所选权重完整说明、SHA、请求与推理参数快照
    state.json、run.log         执行状态和日志
    placement_audit.json        参数加载/显存放置核验、是否复用及准备耗时
    summary.json               完整任务成绩、权重SHA、原始科学源码SHA
    case_*/                    原始动作、相机帧、视频和records_audit.json
    live_*.mp4                 浏览器播放副本
  video_cache/                 按需生成的历史录像播放副本
```

`runs`沿用已配置的服务器存储挂载，新推理产物继续写入服务器。任务中断时保留已生成数据和错误日志，不替换旧历史结果。原历史视频及旧网页演示目录仍保留。

2026-11-11网页修改的CPU回归检查可执行：

```bash
/home/yhn/miniforge3/envs/fastwam/bin/python -m unittest discover -s tests -p 'test_fastwam_web_runtime.py' -v
```

逐帧播放器的独立JavaScript检查位于 `tests/fastwam_frame_player_checks.js`，在加载播放器脚本后调用 `checkFastWAMFramePlayer()`，覆盖20 Hz节奏、分批到帧、任务切换和旧请求隔离。
