# GPU 资源估算（用于申请资源）

本文给出跑通 Physical AI 演示所需的 GPU 资源。所有数字都来自上游
[aws-samples/sample-the-physical-ai-toolchain-on-aws](https://github.com/aws-samples/sample-the-physical-ai-toolchain-on-aws)
里**实际跑过并记录**的配置，括号里注明了当时用的 AWS 机型，方便对照报价。
本仓库在 Kubernetes 上还没有用 GPU 跑过，GPU 档位（`workloads.yaml` 里的 `gpu` profile）是按这些数字预留的。

## 结论：申请哪一档

| 档位 | GPU | 整机配置（建议） | 能演示什么 |
|---|---|---|---|
| **A. 最小闭环** | **1 × L40S 48GB** | 32 vCPU / 256 GiB 内存 / 1 TB NVMe | GR00T 微调（N1.6，或冻结视觉塔的 N1.7）→ Isaac Lab Arena 仿真评测 → 校验 → 门禁 → 注册，各步串行，冒烟一轮约 30 分钟 |
| **B. 推荐** | **4 × L40S 48GB（单机）** | 64 vCPU / 512 GiB 内存 / 2 TB NVMe | A 的全部；外加 GR00T N1.7 全量微调（连视觉塔一起训，必须 4 卡），或者 4 张卡并行跑：微调 + 仿真评测 + Isaac Lab 强化学习 + Cosmos 3 Nano 生成数据 |
| C. 可选，按需短租 | 8 × H100 80GB | 一台 8 卡机器 | Cosmos 3 Super 世界模型生成（高质量合成视频）。只在需要时租几小时，不建议常驻 |

**建议申请 B 档。** A 档能证明流程可行，但同一时间只能跑一个任务，也做不了 N1.7 的全量微调。
B 档的 4 卡机器足够做一个完整的现场演示，平时利用率也能做到够用（见下面的月用量估算）。

## 显卡型号的硬性要求

- **仿真类负载必须用 RTX 架构的卡**：Isaac Sim / Isaac Lab / Arena 需要光追渲染。
  可选 L40S、L40、RTX 6000 Ada、RTX PRO 6000 Blackwell。
  **A100 / H100 没有 RT Core，跑不了仿真**，只能用来训练和跑 Cosmos。
- **单卡显存至少 48GB**：GR00T 微调在 48GB 单卡上验证通过；24GB 的卡（L4、A10G）只在 4 卡组合下跑过 N1.6，没有单卡验证。
- **驱动**：上游验证用的是 R595 驱动（595.71.05）配 Isaac Lab 3.0.0-beta2；旧版 Isaac Lab 2.1 / Isaac Sim 4.5 在这个驱动上会崩溃。
  Kubernetes 上用 NVIDIA GPU Operator 统一管理驱动和 device plugin。

## 各负载的实测数据

| 负载 | 最低 GPU | 实测配置 | 实测耗时 |
|---|---|---|---|
| GR00T N1.7 微调，冻结视觉塔（`TUNE_VISUAL=0`） | 1 × L40S 48GB | g6e.4xlarge（16 vCPU / 128 GiB） | 15 步冒烟：提交到完成 28 分 27 秒，其中 21 分钟在开机和拉 22.6GB 镜像，真正训练 125 秒（8.3 秒/步）；按这个速度 10000 步约 23 小时 |
| GR00T N1.7 全量微调（`TUNE_VISUAL=1`） | **4 × L40S**（单卡 OOM：仅优化器状态就约 41GB） | ml.g6e.12xlarge（48 vCPU / 384 GiB） | 100 步 917 秒；10000 步估计 8–10 小时 |
| GR00T N1.6 微调 | 1 × L40S 48GB（上游文档列为最低配置） | ml.g6e.4xlarge | 完整训练在 4 × A10G（ml.g5.12xlarge）上约 11 小时 |
| Isaac Lab Arena 仿真评测 | 1 × L40S（必须 RTX） | g6e.8xlarge（32 vCPU / 256 GiB），磁盘：根分区 90 GiB 空闲 + 250 GiB 临时盘 | 200 步训练 + 3 个评测回合：27–32 分钟（同一台机器串行） |
| Isaac Lab 强化学习（G1 行走） | 1 × L40S | g6e.4xlarge | 每次 15–30 分钟 |
| Cosmos 3 Nano（世界模型，合成数据） | 1 × 48GB（需开 VAE tiling） | g6e.4xlarge | 每段视频 10–12 分钟（189 帧 720p），权重约 33GB |
| Cosmos 3 Super | 8 × H100 80GB | p5.48xlarge | 每段视频 2–8 分钟，权重约 126GB |
| Isaac Sim 交互工作站 | 1 × L40S | g6e.4xlarge | 按使用时长计 |
| DreamZero 14B LoRA 微调（可选） | 单卡 80GB 以上（48GB 会 OOM） | ml.g7e.24xlarge（GPU 数量需另行核实） | 1000 步 4 小时 11 分 |

## 月用量估算（B 档，演示和小规模迭代）

| 活动 | 次数 / 月 | 每次 GPU 小时 | 合计 GPU 小时 |
|---|---|---|---|
| 闭环冒烟（单卡微调 + 评测） | 20 | 0.5–1 | 10–20 |
| N1.7 全量微调（4 卡 × 8–10 小时） | 2 | 32–40 | 64–80 |
| 仿真评测（完整回合数） | 20 | 0.5–1 | 10–20 |
| Isaac Lab 强化学习 | 10 | 0.5 | 5 |
| Cosmos 3 Nano 生成 | 50 段视频 | 0.2 | 10 |
| **合计** | | | **约 100–135 GPU 小时** |

一台 4 卡机器每月约有 2900 GPU 小时，演示阶段利用率不到 5%。所以：

- **有自有机房或共享 GPU 池**：申请 B 档的 4 卡配额，按需占用，不必独占整机。
- **走云上按需计费**：上面的用量约等于每月 100–135 个 L40S 卡时，可以直接按这个数申请预算。

## 除 GPU 外还需要的资源

| 资源 | 规格 | 用途 |
|---|---|---|
| Kubernetes 控制面和系统节点 | 3 × (8 vCPU / 32 GiB) | Temporal、worker、对象存储、监控 |
| 对象存储（S3 兼容） | 可用容量 2 TB 起 | 数据集、checkpoint（GR00T 3B 每个约 6–12GB）、评测证据、模型权重缓存 |
| GPU 节点本地 NVMe | 每台 1–2 TB | 镜像缓存（Isaac Lab 基础镜像约 16GB，Arena 镜像更大）、HF 权重缓存、临时数据 |
| 网络 | 能访问 nvcr.io 和 huggingface.co（或者提供镜像站） | 拉取 NVIDIA 镜像和模型权重 |
| 账号 | NVIDIA NGC API Key、HuggingFace Token（需同意 GR00T 模型条款） | 拉镜像、下载权重 |

## 什么时候需要更多资源

- **多机分布式训练**：要用 InfiniBand / RoCE 网络（NVIDIA Network Operator），调度上要加 gang scheduling（Kueue 或 Volcano）。演示阶段不需要。
- **大规模合成数据（Cosmos Super）**：按项目批次短租 8 × H100。
- **镜像拉取是冷启动的大头**：GR00T 训练镜像 22.6GB，在 AWS 上光拉镜像就花了约 21 分钟。集群内放一个镜像仓库缓存，GPU 节点保留本地镜像，可以把每次任务的启动时间压到分钟级。
