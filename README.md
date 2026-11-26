# physical-ai-on-k8s

把 [aws-samples/sample-the-physical-ai-toolchain-on-aws](https://github.com/aws-samples/sample-the-physical-ai-toolchain-on-aws)
的核心计算流程搬到**纯 Kubernetes** 上，不依赖 SageMaker、AWS Batch、S3、ECR、Secrets Manager 或 IAM。
编排用 **Temporal**，模型注册只定义接口（默认写对象存储，W&B 的实现已写好）。

当前状态：**架构和 CPU 雏形**。整条流水线可以在本机（不需要集群）或任意 K8s 集群上用 CPU 跑通；
真实的 GPU 负载（GR00T 微调、Isaac Lab Arena 仿真评测）已经在 workload 目录里预留好，等有卡就切换 profile。
需要多少卡见 [docs/gpu-resource-estimate.md](docs/gpu-resource-estimate.md)。

## 流水线

```
Temporal workflow  TrainEvalWorkflow
  FineTune ──► SimEval ──► Validate ──► SuccessGate ──► Register
  (GPU)        (GPU,RTX)   (CPU)        (workflow 内判断)  (ModelRegistry 接口)
```

和上游 SageMaker Pipeline 是同一张图。每一步是一个 **task**，由 executor 跑成一个 K8s Job（或本地进程）：

```
            ┌──────────────── Kubernetes Job (一个 task) ────────────────┐
 inputs ──► │ init: stage-in   下载各 channel 到 /opt/ml/input/data/<ch>   │
 (S3 API)   │ main: 负载镜像   原样运行，读 SM_CHANNEL_* / SM_HP_*          │
            │ side: stage-out  等 main 退出，上传 /opt/ml/model → output_uri│ ──► outputs
            └────────────────────────────────────────────────────────────┘
```

- **任务约定沿用 SageMaker 的目录和环境变量**（`/opt/ml/model`、`SM_CHANNEL_<NAME>`、`SM_HP_<NAME>`）。
  上游 NVIDIA/AWS 的训练和评测镜像因此**不用改代码**，变的只是谁来填充输入、谁来取走输出。
  详见 [src/pai_k8s/contract.py](src/pai_k8s/contract.py)。
- **对象存储只认 S3 API**：SeaweedFS、Ceph RGW、MinIO、Garage 都可以，通过 `S3_ENDPOINT_URL` 指过去；也支持 `file://`（本地或共享盘）。
- **调度**：单机任务（含单机多卡）用默认调度器的普通 Job 就够了，**不需要 KAI Scheduler**。
  多机分布式训练时再加 Kueue/Volcano 做 gang scheduling。
- **容错**：Job 名由 (run, step) 确定。worker 重启或滚动升级时，正在跑的 Job **不会被删**，下一次 activity 重试会接管它；
  只有 workflow 被取消时才删 Job，释放 GPU。这两种情况都在集群里实测过。

## 代码结构

```
src/pai_k8s/
  contract.py            任务约定：目录、环境变量
  workloads.yaml         workload 目录：每个负载的 cpu-mock / gpu profile（镜像、命令、资源、节点选择）
  catalog.py             读取 workload 目录
  storage.py             对象存储（S3 API / file://）
  executors/
    kubernetes.py        task → K8s Job（stage-in / main / stage-out），等待、接管、失败诊断
    local.py             task → 本地子进程，同样的目录约定
    osmo.py              task → NVIDIA OSMO workflow（多集群、KAI 配额和抢占、exec），见 docs/osmo.md
  orchestration/
    workflows.py         Temporal workflow：TrainEvalWorkflow
    activities.py        run_task / register_model，中断策略
    worker.py            pai-worker
  registry/              ModelRegistry 接口；store（默认）/ noop / wandb 实现
  runtime/task_cli.py    pai-task stage-in / stage-out
  tasks/
    mock_finetune.py     GR00T 微调的 CPU 替身（同样的输入输出和指标格式）
    mock_simeval.py      Arena 评测的 CPU 替身（同样的 metrics.json 格式）
    validate.py          评测证据校验（真实逻辑）：成功率与逐任务/逐回合记录一致，评测的 checkpoint 就是被注册的那个
deploy/
  base/                  worker + RBAC（生产可复用）
  dev/                   开发栈：Temporal dev server + SeaweedFS + 开发用密钥
  kind/cluster.yaml      本地 kind 集群
  osmo-local/            本地 OSMO 6.2（kind，CPU）：up.sh 一键部署
docs/gpu-resource-estimate.md  GPU 资源申请
docs/osmo.md           OSMO 执行层：映射方式、本地运行、部署时踩过的坑
```

## 本地跑（不需要集群）

```sh
uv venv --python 3.12 && uv pip install -e ".[dev]"
.venv/bin/pai local-run           # 内嵌 Temporal dev server + 本地进程 executor
.venv/bin/pytest                  # 端到端测试：通过、门禁拒绝、证据造假被拦、坏数据集、中断策略
```

## 在 Kubernetes 上跑（CPU）

```sh
scripts/dev-up.sh                 # kind 集群 + 构建镜像 + 部署 deploy/dev + 跑一次流水线
# 或在已有集群上：
kubectl apply -k deploy/dev
kubectl -n pai exec deploy/pai-worker -- pai demo-dataset --out s3://pai-artifacts/datasets/demo
kubectl -n pai exec deploy/pai-worker -- pai run --dataset s3://pai-artifacts/datasets/demo \
    --artifact-root s3://pai-artifacts --run-id demo-1 --no-wait
kubectl -n pai exec deploy/pai-worker -- pai wait demo-1
kubectl -n pai port-forward svc/temporal 8233     # Temporal UI: http://localhost:8233
```

`pai render-job --workload simeval --profile gpu` 可以打印任意 task 会生成的 Job 清单。

## 用 OSMO 执行（可选）

`PAI_EXECUTOR=osmo` 时每个 task 提交为一个 OSMO workflow：Temporal 仍然管流水线，
OSMO 管放到哪个集群、GPU 配额、抢占和交互式调试。工作负载镜像不用改。
本地 kind 上的完整流程和注意事项见 [docs/osmo.md](docs/osmo.md)。

## 切到 GPU

1. 集群装 NVIDIA GPU Operator（驱动、device plugin、GPU Feature Discovery 打的 `nvidia.com/gpu.product` 标签）。
2. 构建上游镜像（`containers/gr00t-training`、Arena 评测镜像），推到你的镜像仓库，设置 `PAI_REGISTRY`。
3. 按实际卡型调整 [workloads.yaml](src/pai_k8s/workloads.yaml) 里 `gpu` profile 的 `node_selector` 和资源。
4. 给 worker 配上 HF / NGC token（Secret），运行时加 `--profile gpu`。

## 模型注册

`ModelRegistry.register(candidate) -> RegisteredModel`，要求对同一个 checkpoint 摘要幂等。
用 `PAI_REGISTRY=store|noop|wandb` 选择实现。W&B 版本把 checkpoint 作为引用型 model artifact 记录（不拷贝数据），
并 link 到 registry collection。它**还没有在真实的 W&B 上跑过**。换 MLflow 或自研系统就再加一个类。

## 从 AWS 版本迁移的对照

| AWS 版本 | 这里 |
|---|---|
| SageMaker Training / AWS Batch | K8s Job（`executors/kubernetes.py`） |
| SageMaker Pipelines | Temporal workflow |
| SageMaker Model Registry | `ModelRegistry` 接口 |
| S3 | 任意 S3 兼容存储（开发环境用 SeaweedFS） |
| `AWS_BATCH_JOB_*` / SageMaker 环境 | `contract.py` 里同名的 `SM_*` 约定，由 stage-in 提供 |
| ECR / CodeBuild、Secrets Manager、IAM/IRSA、CloudWatch、Terraform | 不在本仓库范围（镜像仓库、密钥、监控、IaC 用你们现有的） |
| OSMO + KAI Scheduler | 不需要：编排换成 Temporal，单机任务用默认调度器 |

## 尚未完成

- GPU 负载没有在 K8s 上实际跑过（没有卡）。
- 还没接入 Isaac Lab 强化学习、Cosmos 生成、GR00T 推理服务（workload 目录模式相同，加条目和 workflow 即可）。
- 多机分布式训练（JobSet / PyTorchJob + Kueue）。
- 生产部署：Temporal 用 Helm chart + PostgreSQL，正式的对象存储和密钥管理。
