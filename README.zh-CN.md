# physical-ai-on-k8s

[English](README.md) | **简体中文**

把 [aws-samples/sample-the-physical-ai-toolchain-on-aws](https://github.com/aws-samples/sample-the-physical-ai-toolchain-on-aws)
的 Physical AI 飞轮搬到**纯 Kubernetes** 上，不依赖 SageMaker、AWS Batch、S3、ECR、Secrets Manager 或 IAM。
编排用 **Temporal**，模型注册只定义接口（默认写对象存储，W&B 的实现已写好）。

设计文档：[docs/design.md](docs/design.md)（平台的完整设计）。演示与验证记录：[docs/demo.md](docs/demo.md)（现在已经跑通了什么）。

当前状态：**架构和 CPU 演示**。所有流水线都可以在本机（不需要集群）或任意 K8s 集群上用 CPU 跑通，
其中数据接入、数据合并、证据校验是真实逻辑，强化学习是一个真的会学的小环境；
GPU 负载（GR00T、Isaac Lab Arena、Isaac Lab、Cosmos）的接口和资源已经预留，见
[docs/gpu-workloads.md](docs/gpu-workloads.md)，需要多少卡见 [docs/gpu-resource-estimate.md](docs/gpu-resource-estimate.md)。

## 流水线

```
FlywheelWorkflow        真实示教进来 → 合成数据扩充 → 训练 → 评测 → 门禁 → 注册
  Ingest ──► Generate ──► Merge ──► TrainEvalWorkflow（子 workflow）
  (真实)      (Cosmos)     (真实)

TrainEvalWorkflow       上游 SageMaker Pipeline 的同一张图
  FineTune ──► [PolicyServer] ──► SimEval ──► Validate ──► SuccessGate ──► Register
  (GR00T)      (服务，可选)        (Arena)      (真实)       (workflow 内)    (ModelRegistry)

  同一个 workflow 也跑强化学习：rl-train ──► rl-eval ──► Validate ──► Gate ──► Register
```

| 命令 | 流水线 |
|---|---|
| `pai local-run --pipeline flywheel --raw-zip ur3_episodes_001_027.zip` | 真实 UR3 遥操作数据 → LeRobot → 合成扩充 → 训练评测注册 |
| `pai local-run --pipeline train-eval --serve-policy` | 训练 → 起策略推理服务 → 评测调用服务 → 校验 → 注册 |
| `pai local-run --pipeline rl` | 强化学习训练 → 回放评测 → 校验 → 注册 |

每一步是一个 **task**，由 executor 跑成一个 K8s Job（或本地进程，或 OSMO workflow）：

```
            ┌──────────────── Kubernetes Job (一个 task) ────────────────┐
 inputs ──► │ init: stage-in   下载各 channel 到 /opt/ml/input/data/<ch>   │
 (S3 API)   │ main: 负载镜像   原样运行，读 SM_CHANNEL_* / SM_HP_*          │
            │ side: stage-out  等 main 退出，上传 /opt/ml/model → output_uri│ ──► outputs
            └────────────────────────────────────────────────────────────┘
```

长期运行的负载（`kind: service`，比如策略推理服务）是 Deployment + Service，就绪后把地址交给下游步骤，用完由
workflow 停掉（失败或取消时也会停）。

- **任务约定沿用 SageMaker 的目录和环境变量**（`/opt/ml/model`、`SM_CHANNEL_<NAME>`、`SM_HP_<NAME>`）。
  上游 NVIDIA/AWS 的训练和评测镜像因此**不用改代码**。详见 [src/pai_k8s/contract.py](src/pai_k8s/contract.py)。
- **对象存储只认 S3 API**：SeaweedFS、Ceph RGW、MinIO、Garage 都可以，通过 `S3_ENDPOINT_URL` 指过去；也支持 `file://`。
- **调度**：单机任务用默认调度器的普通 Job 就够了；多集群、配额、抢占交给可选的 OSMO 执行层。
- **容错**：Job 和服务的名字由 (run, step) 确定。worker 重启时正在跑的 Job 不会被删，下一次重试接管它；
  workflow 被取消时才删，释放 GPU。都在集群里实测过。
- **证据链**：validate 校验成功率和逐任务、逐回合记录一致，并且被评测的 checkpoint（或被服务的 checkpoint）
  就是要注册的那个（内容摘要相同）。注册的版本号就是这个摘要。

## 和 AWS 版本的对应

| AWS 版本 | 这里 | 状态 |
|---|---|---|
| 数据接入（Zarr → LeRobot） | `ingest` | 真实，复用上游转换器 |
| Cosmos 世界模型生成 | `generate` + `cosmos-server` | CPU 替身；GPU 客户端待开发 |
| GR00T 微调（SageMaker / Batch） | `finetune` | CPU 替身；GPU 用上游镜像 |
| GR00T 推理服务（SageMaker endpoint） | `policy-server`（service） | CPU 替身，同一 HTTP 接口 |
| Isaac Lab Arena 评测 + 校验 + 门禁 + 注册 | `simeval` + `validate` + workflow | 校验是真实逻辑 |
| Isaac Lab 强化学习 | `rl-train` + `rl-eval` | 真实小型 RL；GPU 用上游镜像 |
| SageMaker Pipelines | Temporal workflow | |
| SageMaker Model Registry | `ModelRegistry` 接口 | |
| OSMO on EKS | `OsmoExecutor` + 本地 OSMO | 见 [docs/osmo.md](docs/osmo.md) |
| S3、ECR | 任意 S3 兼容存储、任意镜像仓库 | |
| Terraform（基础设施） | Helm chart + Terraform 模块 | 见 docs/install.md |
| IAM、Secrets Manager、CloudWatch | 不在本仓库范围 | |

## 代码结构

```
src/pai_k8s/
  contract.py            任务约定：目录、环境变量
  workloads.yaml         workload 目录：kind（job/service）、每个 profile 的镜像、命令、资源、节点选择
  catalog.py, storage.py, lerobot.py, digest.py
  executors/
    kubernetes.py        task → Job；service → Deployment + Service；接管、失败诊断
    local.py             本地子进程（服务在空闲端口上）
    osmo.py              NVIDIA OSMO workflow，见 docs/osmo.md
  orchestration/
    workflows.py         TrainEvalWorkflow、FlywheelWorkflow
    activities.py        run_task / start_service / stop_service / register_model，中断策略
    worker.py            pai-worker
  registry/              ModelRegistry 接口；store（默认）/ noop / wandb
  runtime/task_cli.py    pai-task stage-in / stage-out
  tasks/
    ingest_zarr.py       真实：Zarr 遥操作 → LeRobot v2（vendor/ 里是上游转换器原文）
    mock_generate.py     Cosmos Transfer 的 CPU 替身
    merge_datasets.py    真实：合并 LeRobot 数据集（重编号、合并任务表、重算统计）
    mock_finetune.py     GR00T 微调替身
    mock_policy_server.py  GR00T 推理服务替身（/ping、/invocations、/info）
    mock_simeval.py      Arena 评测替身（可通过 policy_server_url 调用服务）
    rl_train.py, rl_eval.py, cartpole.py   真实的小型 RL（Isaac Lab 的替身）
    validate.py          真实：评测证据校验
charts/physical-ai/      一站式 Helm chart
infra/terraform/         Terraform 模块（包装 chart）
deploy/                  kind 配置、本地 OSMO
docs/                    design.md、demo.md、install.md、gpu-workloads.md、gpu-resource-estimate.md、osmo.md
```

## 本地跑（不需要集群）

```sh
uv venv --python 3.12 && uv pip install -e ".[dev]"
pai local-run --pipeline flywheel --raw-zip <上游 repo>/training/data/ur3_episodes_001_027.zip --max-episodes 3 --serve-policy
pai local-run --pipeline rl
pytest                            # 37 个测试，含三条流水线端到端
```

`pai local-run` 内嵌 Temporal dev server，stdout 只输出结果 JSON。

## 在 Kubernetes 上安装

一条命令装齐 worker、RBAC、workload 目录、Temporal、对象存储（演示默认值，生产可指向已有服务）：

```sh
helm install pai charts/physical-ai -n physical-ai --create-namespace --wait
# 或者 IaC：
terraform -chdir=infra/terraform init && terraform -chdir=infra/terraform apply -var-file=examples/dev.tfvars
```

然后在 worker 里跑流水线（`helm status pai -n physical-ai` 会打印这些命令）：

```sh
W="kubectl -n physical-ai exec deploy/pai-physical-ai-worker --"
$W pai run --pipeline rl --artifact-root s3://pai-artifacts --run-id rl-1
pai upload-raw --zip ur3_episodes_001_027.zip --episodes 3 --out s3://pai-artifacts/raw/ur3   # S3_ENDPOINT_URL 指向集群存储
$W pai run --pipeline flywheel --raw s3://pai-artifacts/raw/ur3 --serve-policy --artifact-root s3://pai-artifacts --run-id fly-1
kubectl -n physical-ai port-forward svc/pai-physical-ai-temporal 8233     # Temporal UI
```

本地 kind 一键演示：`scripts/dev-up.sh`。完整说明（生产配置、升级、卸载、验证记录）见 [docs/install.md](docs/install.md)。
`pai render-job --workload simeval --profile gpu` 打印任意 task 会生成的 Job 清单。

## 用 OSMO 执行（可选）

`PAI_EXECUTOR=osmo` 时每个 task 提交为一个 OSMO workflow：Temporal 仍然管流水线，OSMO 管放到哪个集群、
GPU 配额、抢占和交互式调试，并且边缘集群（NAT 后面）可以主动接入。服务型负载不走 OSMO。
见 [docs/osmo.md](docs/osmo.md)。

## 模型注册

`ModelRegistry.register(candidate) -> RegisteredModel`，对同一个 checkpoint 摘要幂等。
`PAI_REGISTRY=store|noop|wandb` 选择实现。W&B 版本把 checkpoint 作为引用型 model artifact 记录并 link 到 registry，
**还没有在真实的 W&B 上跑过**。

## 尚未完成

- GPU 负载没有在 K8s 上跑过（没有卡）；三个 GPU 部件待开发：Cosmos 客户端、Isaac Lab 评测脚本、
  Arena 指标里的 `checkpoint_digest`（见 docs/gpu-workloads.md）。
- 多机分布式训练（JobSet / PyTorchJob + 整组调度）。
- 生产部署的外部依赖（Temporal + PostgreSQL、S3、W&B）chart 已支持接入，但没有在真实服务上验证过。

## 许可证

本项目采用 [Apache License 2.0](LICENSE)。
[Zarr 转 LeRobot 转换脚本](src/pai_k8s/tasks/vendor/convert_zarr_to_lerobot.py) 来自 AWS 示例项目，保留了原始版权声明。
