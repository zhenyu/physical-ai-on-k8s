# 演示与验证记录

[设计文档](design.md)讲的是平台要做成什么样。本文讲**现在已经做出来、并且实际跑过的部分**：
跑了什么、结果是什么、怎么复现，以及哪些还没有做。

一句话：平台骨架（设计文档实施路线的第一阶段）已经完成，整条飞轮在 Kubernetes 上端到端跑通；
需要 GPU 的环节目前用 CPU 替身代替，等 GPU 到位后换成真实负载。

## 1. 跑通了什么

全部在本地 Kubernetes（kind）集群上实测，没有用到任何云服务。

| 演示 | 内容 | 结果 |
|---|---|---|
| 一键安装 | `helm install` 一条命令装好 worker、权限、Temporal、对象存储，并建好 bucket | 约 30 秒完成 |
| 飞轮流水线 | 上游自带的 3 条真实 UR3 遥操作数据 → 转成 LeRobot 格式 → 生成 6 条合成数据 → 合并成 9 条（972 帧）→ 训练 → 启动推理服务 → 评测 → 校验 → 门禁 → 注册 | 成功率 0.6，通过门禁，注册版本 `3bd48c62ca62` |
| 推理服务 | 流水线自动拉起一个 Deployment + Service，评测通过集群内地址调用它 | 评测完成后服务被自动回收 |
| 强化学习流水线 | 训练 → 回放评测 → 校验 → 门禁 → 注册 | 训练 40 轮：满分 500，成功率 1.0，注册；只训练 1 轮：被门禁拦下，不注册 |
| Terraform | 同一套安装用 Terraform 模块完成 | apply 约 17 秒；按输出的命令跑通强化学习流水线；destroy 后卸载干净 |
| OSMO 执行层 | 在本地部署 OSMO 6.2，同一条训练评测流水线改由 OSMO 执行 | 跑通；产出模型的内容摘要与 Kubernetes 执行器跑出来的完全一致 |

## 2. 可靠性实测

| 场景 | 做法 | 结果 |
|---|---|---|
| 平台升级时任务不中断 | 任务运行中重启 pipeline worker | 任务继续运行，新的 worker 约 20 秒后接管，流水线正常完成 |
| 取消后释放资源 | 任务运行中取消流水线 | 约 10 秒内流水线结束，任务被删除 |
| 升级不丢数据 | `helm upgrade` | 存储密钥不变，存储不重启，升级前的数据仍可读 |
| 配置错误 | 提交不合法的任务清单 | 立即失败并报出原因，不重试 |
| 成绩造假 | 篡改评测报告里的成功率 | 被校验步骤拦下，不注册（自动化测试覆盖）。校验还会比对被评测模型和待注册模型的内容摘要 |
| 配置缺失 | Terraform 缺少必填项 | plan 阶段报错 |

仓库里有 37 个自动化测试，包含三条流水线的端到端运行，全部通过。

## 3. 哪些是真的，哪些是替身

| 环节 | 现状 |
|---|---|
| 流水线编排、任务执行、服务启停、存储、模型注册、一键安装 | 真实实现 |
| 数据接入（Zarr → LeRobot） | 真实实现，直接使用上游的转换器，用的是真实数据 |
| 数据合并 | 真实实现 |
| 评测证据校验、门禁 | 真实实现 |
| 强化学习 | 真实的训练和评测，但环境是一个小型倒立摆，代替 Isaac Lab |
| GR00T 微调 | CPU 替身：输入输出格式与真实负载一致，不做真正的训练 |
| Isaac Lab Arena 仿真评测 | CPU 替身：输出格式与 Arena 一致 |
| Cosmos 合成数据 | CPU 替身：生成格式正确的合成数据，不是真的视频生成 |
| GR00T 推理服务 | CPU 替身：HTTP 接口与上游一致 |

替身的作用是在没有 GPU 的情况下验证平台本身：数据在各环节之间怎么传、失败怎么处理、证据怎么校验。
这些逻辑不依赖 GPU。真实负载的镜像、命令、资源配置已经写在负载目录的 GPU 档位里，没有运行过。

## 4. 还没有做的

| 项目 | 说明 |
|---|---|
| GPU 上运行真实负载 | 没有 GPU。拿到后还需要开发三处：调用 Cosmos 服务的客户端、Isaac Lab 策略的评测脚本、Arena 结果里加入模型摘要。详见 [gpu-workloads.md](gpu-workloads.md) |
| 对接生产依赖 | 外部 Temporal、外部 S3、Weights & Biases 的接入已经实现，但没有在真实服务上跑过 |
| 设计文档第三到第五阶段的内容 | 排队与配额、超参搜索、多机训练、DreamZero、交互式工作站、边缘接入、模型导出、智能体：只有设计，没有实现 |
| OSMO 多集群和边缘 | 本地只验证了单集群的 OSMO；多集群和边缘接入没有验证 |

## 5. 十分钟复现

本机不需要集群：

```sh
uv venv --python 3.12 && uv pip install -e ".[dev]"
pai local-run --pipeline rl
pai local-run --pipeline flywheel --raw-zip <上游仓库>/training/data/ur3_episodes_001_027.zip --max-episodes 3 --serve-policy
pytest
```

在任意 Kubernetes 集群上：

```sh
helm install pai charts/physical-ai -n physical-ai --create-namespace --wait
kubectl -n physical-ai exec deploy/pai-physical-ai-worker -- pai run --pipeline rl --artifact-root s3://pai-artifacts
kubectl -n physical-ai port-forward svc/pai-physical-ai-temporal 8233    # 在 Temporal 界面里看流水线
```

本地 kind 一键演示：`scripts/dev-up.sh`。安装的详细说明见 [install.md](install.md)，OSMO 见 [osmo.md](osmo.md)。

## 6. 下一步需要什么

进入第二阶段需要 GPU：起步 1 张 L40S，推荐单机 4 张 L40S。申请依据见 [gpu-resource-estimate.md](gpu-resource-estimate.md)。
