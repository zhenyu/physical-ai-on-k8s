# GPU 负载接口

每个计算步骤是一个 **workload**（[workloads.yaml](../src/pai_k8s/workloads.yaml)），有一个现在就能跑的 CPU 版本
（`cpu-mock` 或 `default`）和一个 `gpu` 版本。流水线代码不区分两者，运行时 `--profile gpu` 切换。
本文写清楚每个 GPU 版本要满足的**接口**、它的**实现状态**和**资源**，拿到 GPU 之后按这里逐项落地。

资源数字来自上游 aws-samples/sample-the-physical-ai-toolchain-on-aws 的实测，申请口径见
[gpu-resource-estimate.md](gpu-resource-estimate.md)。

## 通用约定（所有 workload）

任务容器里（详见 [contract.py](../src/pai_k8s/contract.py)）：

| 路径 / 变量 | 含义 |
|---|---|
| `/opt/ml/input/data/<channel>/`，`SM_CHANNEL_<CHANNEL>` | 每个输入 channel，执行前已下载好 |
| `/opt/ml/input/config/hyperparameters.json`，`SM_HP_<NAME>` | 超参数（字符串） |
| `/opt/ml/model/`，`SM_MODEL_DIR` | 主输出，上传到 `<output_uri>/model/`；指标写 `metrics.json` |
| `/opt/ml/output/data/`，`SM_OUTPUT_DATA_DIR` | 次要输出 |
| 退出码 | 0 成功；非 0 视为任务失败，不自动重试 |

`kind: service` 的 workload 额外：监听 `PAI_SERVICE_PORT`（等于目录里的 `port`），`health_path` 返回 200 表示就绪；
在 K8s 上以 Deployment + Service 运行，地址 `http://<name>.<namespace>.svc:<port>`。

GPU 节点要求：NVIDIA GPU Operator（驱动 + device plugin + GPU Feature Discovery 的 `nvidia.com/gpu.product` 标签），
GPU 污点 `nvidia.com/gpu:NoSchedule`。仿真类负载必须是 RTX 架构（L40S / L40 / RTX 6000 Ada / RTX PRO 6000），A100/H100 不行。

## 状态一览

| workload | 步骤 | CPU 版本 | GPU 版本状态 | GPU |
|---|---|---|---|---|
| `ingest` | 原始遥操作 → LeRobot | **真实**（上游转换器） | 不需要 GPU | – |
| `generate` | 合成数据 | 替身（复制视频） | **待开发**：调用 cosmos-server 的客户端 | –（GPU 在 cosmos-server） |
| `cosmos-server` | Cosmos 3 服务 | 无 | 上游镜像 + 命令，**未在 K8s 上跑过** | 1 × 48GB（Nano）/ 8 × H100（Super） |
| `merge` | 合并数据集 | **真实** | 不需要 GPU | – |
| `finetune` / `finetune-n17` | GR00T 微调 | 替身 | 上游镜像**原样可用**，未在 K8s 上跑过 | 1 × L40S；N1.7 全量 4 × L40S |
| `policy-server` | GR00T 推理服务 | 替身（同一 HTTP 接口） | 上游镜像 + 一行包装，未跑过；见下文接口差异 | 1 × ≥24GB |
| `simeval` | Arena 闭环评测 | 替身 | 上游镜像**原样可用**，未跑过 | 1 × L40S（RTX） |
| `validate` | 证据校验 | **真实** | 不需要 GPU | – |
| `rl-train` | Isaac Lab 强化学习 | 真实的小型 RL（cart-pole） | 上游镜像**原样可用**，未跑过 | 1 × L40S（RTX） |
| `rl-eval` | 策略评测 | 真实（cart-pole 回放） | **待开发**：Isaac Lab play + 指标输出 | 1 × L40S（RTX） |

“原样可用”= 上游镜像已经读写同样的 `/opt/ml` 约定，只需构建镜像、推到仓库、设置 `PAI_IMAGE_REGISTRY`（GPU 镜像的仓库前缀）。

## ingest（CPU，真实）

- 输入 channel `raw`：Zarr v3 episode 目录（`episode_*/zarr.json`）或它们的 zip。
- 超参数：`max_episodes`（默认全部）、`camera`（默认 `wrist`）。
- 输出：LeRobot v2 数据集（`meta/ data/ videos/`）+ `metrics.json`（episodes、frames、tasks）。
- 转换用上游 `convert_zarr_to_lerobot.py` 原文（`tasks/vendor/`）；额外修正了它把 `total_tasks` 写死为 1 的问题。

## generate（Cosmos Transfer） {#generate}

- 输入 channel `seed`：LeRobot v2 数据集（真实示教）。
- 超参数：`variants_per_episode`、`prompts`（`;` 分隔）、GPU 版本另需 `cosmos_server_url`。
- 输出：只含合成 episode 的 LeRobot v2 数据集；每条 episode 在 `meta/episodes.jsonl` 里带
  `synthetic: true`、`source_episode`、`prompt`、`generator`；动作轨迹（parquet）沿用源 episode，**视频换成生成的**。
  `metrics.json`：`synthetic_episodes`、`seed_episodes`。

**GPU 版本待开发的部分**：一个 CPU 客户端（`pai_k8s.tasks.cosmos_transfer_client`）。对每条源 episode 的每个视频：

1. `POST {cosmos_server_url}/v1/videos`（multipart），字段沿用上游已验证的 `generate-v2v.sh`：
   `model`、`prompt`、`size=1280x720`、`num_frames=189`、`fps=24`、`num_inference_steps=35`、`guidance_scale=6.0`、
   `max_sequence_length=4096`、`flow_shift=10.0`、`extra_params={"condition_frame_indexes_vision":[0,1],"condition_video_keep":"first"}`、
   `seed`、`input_reference=@episode.mp4`。
2. 轮询 `GET /v1/videos/{id}` 到完成（不要用 `/v1/videos/sync`，它有 600 秒服务端超时）。
3. `GET /v1/videos/{id}/content` 下载，按 LeRobot 的视频路径写入；帧数要和 parquet 对齐（不对齐时按源 episode 长度重采样）。
4. 其余的数据集簿记用现成的 `lerobot.Writer`，和替身版完全一样。

流水线接法：在 `generate` 之前用 `start_service` 起 `cosmos-server`，把地址作为 `cosmos_server_url` 传入，结束后停掉。
和 `policy-server` 的接法相同（见 `TrainEvalWorkflow`），需要在 `FlywheelWorkflow` 里加几行。

## cosmos-server（GPU 服务）

- 镜像 `vllm/vllm-omni:cosmos3`，命令 `vllm serve nvidia/Cosmos3-Nano --omni --vae-use-tiling --host 0.0.0.0 --port 8000`。
- 就绪：`GET /v1/models`。需要 `HF_TOKEN`（Hugging Face 上同意 Cosmos 条款）；首次启动下载权重（Nano 约 33GB，Super 约 126GB），
  建议用持久卷缓存 `HF_HOME`，否则每次启动都要重新下载。
- Super 版本：`nvidia/Cosmos3-Super`，8 × H100，参数见上游 `docs/cosmos3-validated-runbook.md`。

## finetune / finetune-n17（GR00T）

- 输入 channel `training`：LeRobot v2 数据集。
- 超参数：`base_model`、`max_steps`、`batch_size`、`learning_rate`、`gradient_accumulation_steps`；N1.7 另有 `EMBODIMENT_CONFIG`、`TUNE_VISUAL`（环境变量）。
- 输出：`/opt/ml/model` 下的 checkpoint。
- 上游镜像：`containers/gr00t-training/Dockerfile`（N1.6）、`Dockerfile.n17`；入口 `train_entrypoint.py` 本来就读 `SM_*`。
- 需要：`HF_TOKEN`（N1.6 是 gated 模型）；拉 NGC 基础镜像需要 NGC key。
- 替身和真实版本的差异：替身用 `checkpoint/weights.json` 表示策略质量；真实 checkpoint 没有这个文件，
  所以 GPU 版的 `simeval` 和 `policy-server` 必须是真实的（它们是）。

## policy-server（GR00T 推理）

- 输入 channel `model`：微调输出。端口 8080，`GET /ping` 就绪，`POST /invocations` 推理。
- 上游镜像 `containers/gr00t-inference`；它从 `/opt/ml/model` 读模型，所以目录里的命令先把 checkpoint 复制过去再启动。
- **接口差异，切换前要处理**：上游 `/invocations` 接收真实观测（图像 base64、关节状态），返回动作；
  CPU 替身接收 `{"observation": {"episode_seed": n}}`，并额外提供 `/info`（返回 checkpoint 摘要，供 validate 证明“被评测的就是被注册的”）。
  GPU 路线有两个选择：
  1. 评测时不起独立服务（`serve_policy=false`）：Arena 评测镜像本身就内置 GR00T 推理服务（上游 `USE_GROOT_SERVER`），这是上游已验证的路径；
  2. 用独立服务：给上游 `serve.py` 加一个 `/info`，并让 Arena 评测通过 `policy_server_url` 调用它。

## simeval（Isaac Lab Arena）

- 输入 channel `model`。超参数：`task_name`（必填）、`num_episodes`、`eval_seed`、`embodiment_tag`、`num_envs`（必须为 1）。
- 输出 `metrics.json`：`success_rate`、`num_episodes`、`per_task[{task_id, task, episodes, success_rate}]`，validate 按这个格式校验。
- 上游镜像：`isaac-lab-arena-on-aws/docker/gr00t`；入口 `python3 /workspace/eval_entry.py`，环境变量已写在目录里。
- **待补**：上游 `metrics.json` 不含 `checkpoint_digest`。要么在评测入口里加一行（对 `/opt/ml/input/data/model` 计算 `pai_k8s.digest.tree_digest`），
  要么在 validate 里对这个字段放宽。建议加，这是“被评测的就是被注册的”这条证据。

## rl-train（Isaac Lab）

- 无输入 channel。超参数：`task`（如 `Isaac-Velocity-Flat-G1-v0`）、`num_envs`、`max_iterations`、`framework`（`rsl_rl`）。
- 上游镜像 `containers/isaac-lab`，入口 `sm-train-entrypoint.sh` 本来就读 `hyperparameters.json`、写 `/opt/ml/model`。
- 实测：1 × L40S（g6e.4xlarge），G1 行走，每次 15–30 分钟。

## rl-eval（Isaac Lab play）— 待开发

- 输入 channel `model`：`rl-train` 的输出。超参数：`task_name`、`num_episodes`、`eval_seed`。
- 输出：和 `simeval` 相同格式的 `metrics.json`（`success_rate`、`num_episodes`、`per_task`、`checkpoint_digest`）以及 `episodes.json`
  （每回合 `success`），这样 validate 和门禁不用改。“成功”的定义按任务定（例如行走任务：回合内未摔倒且速度跟踪误差低于阈值），
  写进评测脚本并在 `metrics.json` 里记录。
- 实现：上游镜像 + 一个基于 Isaac Lab `play.py` 的评测脚本（`/opt/ml/code/eval_policy.py`），统计每回合结果。

## 切换步骤（拿到 GPU 后）

1. 集群装 GPU Operator；确认节点有 `nvidia.com/gpu.product` 标签，按实际卡型改 `node_selector`。
2. 构建上游镜像推到仓库，设置 `PAI_IMAGE_REGISTRY`（GPU 镜像的仓库前缀）；HF / NGC token 放进 Secret，挂给 worker 和任务。
3. 先单步验证：`pai render-job --workload finetune --profile gpu` 看清单，`kubectl apply --dry-run=server` 校验，再跑 `--pipeline train-eval --profile gpu`。
4. 补齐“待开发”的三项：`cosmos_transfer_client`、`rl-eval` 评测脚本、Arena `metrics.json` 的 `checkpoint_digest`。
