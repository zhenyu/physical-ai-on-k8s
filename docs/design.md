# 设计文档：Physical AI on Kubernetes

状态：CPU 原型已完成并在 kind 上验证；GPU 部分只有接口，等资源到位。
本文讲整体设计和关键取舍，具体用法见 [install.md](install.md)、[gpu-workloads.md](gpu-workloads.md)、[osmo.md](osmo.md)。

## 1. 背景

[aws-samples/sample-the-physical-ai-toolchain-on-aws](https://github.com/aws-samples/sample-the-physical-ai-toolchain-on-aws)
给出了一条完整的 Physical AI 飞轮：遥操作数据 → 合成数据扩充（Cosmos）→ 策略训练（GR00T / Isaac Lab）→
仿真评测（Isaac Lab Arena）→ 门禁 → 模型注册。它跑在 SageMaker Pipelines、AWS Batch、OSMO on EKS、S3、ECR 上，
离开 AWS 基本没法用。

我们要的是同一条飞轮，但跑在任意 Kubernetes 集群上：自建机房、其他云、以后还有边缘设备。

## 2. 目标与非目标

**目标**

1. 功能上对齐 AWS 版本的整条飞轮：数据接入、合成数据、模仿学习训练、强化学习训练、推理服务、仿真评测、门禁、注册。
2. 只依赖 Kubernetes 和 S3 兼容的对象存储，不绑定任何云厂商。
3. 上游 NVIDIA / AWS 的训练和评测镜像**不改代码**就能跑。
4. 一条命令装好（Helm 或 Terraform）。
5. 没有 GPU 时，整条流水线可以用 CPU 跑通，用来验证架构、做演示和开发。

**非目标（当前阶段）**

- 镜像构建和镜像仓库、密钥管理、监控告警。接口留好了，用公司已有的。
- 多机分布式训练（JobSet / PyTorchJob + 整组调度），等单机多卡跑稳以后再做。
- 调度器替换。默认调度器够用；需要配额、抢占、多集群时，接入 OSMO（见第 7 节）。

## 3. 总体架构

```
                    ┌──────────────────────── 控制层 ────────────────────────┐
  pai run / API ──► │ Temporal          流水线状态、重试、超时、取消、历史          │
                    │   └ pipeline worker   workflow 代码 + activity             │
                    │        │                                                 │
                    │        ├─ ModelRegistry 接口 ── store / W&B / noop        │
                    │        └─ Executor 接口                                   │
                    └──────────────┬──────────────┬──────────────┬─────────────┘
                                   │              │              │
                 ┌─────────────────▼──┐  ┌────────▼───────┐  ┌───▼────────────────┐
     执行层      │ KubernetesExecutor │  │ OsmoExecutor   │  │ LocalExecutor      │
                 │ Job / Deployment   │  │ OSMO workflow  │  │ 本机子进程（开发） │
                 └─────────┬──────────┘  └────────┬───────┘  └────────────────────┘
                           │                      │ 多集群、配额、边缘
                 ┌─────────▼──────────────────────▼───────────────────────────┐
     计算层      │ task pod：stage-in ─► 工作负载镜像（原样）─► stage-out       │
                 └─────────┬──────────────────────────────────────────────────┘
                           ▼
     数据层        S3 兼容对象存储：原始数据、数据集、checkpoint、评测报告、注册记录
```

各层只通过一个窄接口和下一层打交道：

| 接口 | 职责 | 已有实现 |
|---|---|---|
| Workflow（Temporal） | 步骤顺序、分支、门禁、重试、取消 | `TrainEvalWorkflow`、`FlywheelWorkflow` |
| `Executor` | 把一个 task 跑完，或起停一个服务 | Kubernetes、OSMO、本地 |
| 任务约定 | 工作负载怎么拿输入、写输出 | SageMaker 风格目录和环境变量 |
| 对象存储 | 步骤之间传数据 | 任意 S3 API、`file://` |
| `ModelRegistry` | 记录通过门禁的模型 | 对象存储、W&B、noop |
| workload 目录 | 每种负载在每个 profile 下用什么镜像、资源、节点 | `workloads.yaml`，可整体替换 |

## 4. 核心概念

**Pipeline（workflow）**：一张步骤图，用 Python 写在 Temporal workflow 里。两条：

```
FlywheelWorkflow     Ingest ─► Generate ─► Merge ─► TrainEvalWorkflow（子 workflow）
TrainEvalWorkflow    Train ─► [PolicyServer] ─► Eval ─► Validate ─► Gate ─► Register
```

模仿学习（GR00T 微调 + Arena 评测）和强化学习（Isaac Lab 训练 + 回放评测）用同一个 `TrainEvalWorkflow`，
只是 workload 不同。

**Task**：一个跑完就退出的步骤，比如一次训练、一次评测。输入是若干命名的 channel（对象存储 URI），
输出是一个目录，写回 `output_uri`。

**Service**：一个长期运行、对外提供 HTTP 的步骤，比如策略推理服务、Cosmos 推理服务。
workflow 负责启动，等它就绪后把集群内地址交给下游步骤，用完（包括失败、取消时）停掉。

**Workload 和 profile**：workload 是"做什么"（`finetune`、`simeval`…），profile 是"在什么硬件上做"
（`cpu-mock`、`gpu`、`gpu-4x`）。同一条流水线换个 profile 就从 CPU 演示切到 GPU，流水线代码不变。

## 5. 关键设计决策

### 5.1 用 Temporal 同时替代 SageMaker Pipelines 和 OSMO 的编排部分

AWS 版本里流水线分两层：SageMaker Pipelines 管 SageMaker 上的步骤，OSMO 管 EKS 上的 GPU 任务，
原因是 SageMaker Pipelines 只能编排 SageMaker 自己的作业。

在纯 K8s 上没有这个限制，一层就够：Temporal 管"做什么、按什么顺序、失败了怎么办"，
"在哪儿跑"交给 Executor。选 Temporal 而不是 Argo Workflows 等 K8s 原生方案，原因是：

- 流水线是普通 Python 代码，门禁、条件分支、子流水线、起停服务写起来就是 if 和函数调用；
- 状态持久化在 Temporal 里，worker 重启、升级不会丢正在跑的流水线；
- 不绑定 K8s，同一套 workflow 能调度 OSMO、本地进程，以后还能接别的执行后端。

代价是多维护一个 Temporal 服务（生产需要 PostgreSQL）。演示环境用单 Pod 的 dev server。

### 5.2 沿用 SageMaker 的任务约定

工作负载看到的是 `/opt/ml/input/data/<channel>`、`/opt/ml/model`、`SM_CHANNEL_*`、`SM_HP_*`，和在 SageMaker 上一模一样。
这样上游的 GR00T、Arena 镜像不改代码就能跑，以后上游更新也能直接拿来用。

数据搬运放在镜像外面：K8s 上是 Pod 里的 stage-in 初始化容器和 stage-out 边车，OSMO 上是一段注入的入口脚本。
工作负载镜像不需要知道自己跑在哪个平台上，也不需要对象存储的凭据。

### 5.3 一个 task 就是一个普通 Kubernetes Job

不用自定义 CRD、不用 operator，也不需要专门的调度器。单机单卡、单机多卡的任务，默认调度器加
`nodeSelector` / toleration 就能放到正确的 GPU 节点上。好处是任何集群装上就能用，排查问题只需要 kubectl。

需要整组调度、配额、抢占、跨集群时，换成 OSMO 执行层（第 7 节），而不是在这一层自己实现。

### 5.4 只认 S3 API

步骤之间只通过对象存储传数据，不用共享文件系统。SeaweedFS、Ceph RGW、MinIO、各家云的对象存储都可以。
演示环境内置 SeaweedFS。

### 5.5 模型注册只是一个接口

`ModelRegistry.register(candidate)`，对同一个 checkpoint 幂等。默认实现把注册记录写在对象存储里；
W&B 实现已经写好（还没在真实 W&B 上验证）。换注册中心只需要新写一个实现，流水线不动。

## 6. 可靠性与正确性

| 场景 | 行为 |
|---|---|
| worker 重启、升级 | 正在跑的 Job 不删；重试的 activity 按确定的名字（由 run 和 step 决定）找到并接管它，GPU 上的进度不丢 |
| 流水线被取消 | 删掉 Job 和服务，释放 GPU；约 10 秒完成 |
| 配置错误（K8s 拒绝清单）、任务本身失败 | 直接判定失败，不白白重试 |
| 节点故障、临时网络错误 | activity 自动重试（3 次） |
| Pod 调度不上、拉不到镜像 | 主动识别，报出原因，不会一直挂着 |

**证据链**：`validate` 步骤是真实逻辑，不是替身。它检查评测报告里的成功率和逐回合记录一致，
并且被评测的（或被服务的）checkpoint 就是要注册的那个，判断依据是两者的内容摘要相同。
注册的版本号就是这个摘要。门禁只看通过了校验的数字。

## 7. 与 OSMO 的关系

两者分工不同：Temporal 管流水线，OSMO 管 GPU 平台。`PAI_EXECUTOR=osmo` 时，每个 task 被提交成一个 OSMO workflow，
流水线代码和工作负载镜像都不变。服务型负载不走 OSMO。

需要 OSMO 的场景：

- **多个集群**：任务放到哪个集群由 OSMO 决定；
- **配额和抢占**：多个团队共用 GPU（OSMO 内置 KAI 调度器）；
- **边缘设备**：计算集群主动连接控制面，所以 NAT 后面的集群（比如 Jetson）也能接入，不需要对外暴露 API server。

只有一个集群时不需要 OSMO，用 Kubernetes executor 就够了。OSMO 执行层已经在本地 OSMO 6.2 上端到端验证过，
细节见 [osmo.md](osmo.md)。

## 8. 部署形态

一个 Helm chart 装齐：pipeline worker、RBAC（只能管理本命名空间的 Job / Deployment / Service）、workload 目录，
以及可选的 Temporal 和对象存储。Terraform 模块只是包装这个 chart，方便纳入现有 IaC。

| | 演示 | 生产 |
|---|---|---|
| Temporal | chart 内置 dev server | 已有 Temporal 集群或 Temporal Cloud |
| 对象存储 | chart 内置 SeaweedFS | 已有 S3 兼容存储 |
| 模型注册 | 对象存储 | W&B |
| 计算 | CPU 替身 | GPU 节点 + 上游镜像（`profile=gpu`） |

## 9. 从 CPU 原型到 GPU

CPU 原型里，凡是需要 GPU 的负载都用替身代替，替身的输入输出格式和真实负载一致；
数据接入、数据合并、证据校验、强化学习（一个小型倒立摆环境）都是真实逻辑。
因此切到 GPU 时，流水线、执行层、存储、注册都不用改，只是 workload 目录里换成 GPU profile。

拿到 GPU 后还要做三件事（详见 [gpu-workloads.md](gpu-workloads.md)）：

1. 调用 Cosmos 推理服务生成合成视频的客户端；
2. Isaac Lab 强化学习策略的评测脚本；
3. Arena 评测结果里加上 checkpoint 摘要，接上证据链。

资源需求见 [gpu-resource-estimate.md](gpu-resource-estimate.md)：最小演示 1 张 L40S，推荐单机 4 张 L40S；
Cosmos 大模型需要 8×H100，建议短期租用。

## 10. 风险与未决问题

| 问题 | 现状 / 计划 |
|---|---|
| GPU 负载没在 K8s 上跑过 | 接口和资源已预留，申请到 GPU 后第一件事就是验证 |
| 生产依赖（外部 Temporal、外部 S3、W&B）没实测 | chart 已支持接入，需要对应环境 |
| 多机分布式训练 | 未做；需要时引入 JobSet 或 PyTorchJob，并加整组调度 |
| 镜像体积大（GR00T、Isaac 镜像几十 GB） | 节点预拉镜像或用镜像缓存，属于平台侧工作 |
| OSMO 只支持 KAI 调度器 | 只影响启用 OSMO 的集群；单集群方案不依赖它 |
| 密钥、监控 | 不在本仓库范围，接公司已有方案 |
