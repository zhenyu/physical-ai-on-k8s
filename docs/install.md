# 一站式安装

两种入口，装的是同一个 Helm chart（[charts/physical-ai](../charts/physical-ai)）：

| 方式 | 命令 | 适合 |
|---|---|---|
| Helm | `helm install pai charts/physical-ai -n physical-ai --create-namespace` | 快速演示、手动运维 |
| Terraform | `terraform -chdir=infra/terraform apply -var-file=examples/dev.tfvars` | 纳入 IaC、和其他基础设施一起管理 |

## 装了什么

默认值是一个完整的 CPU 演示环境，不依赖任何外部服务：

| 组件 | 默认（演示） | 生产（指向已有服务） |
|---|---|---|
| pipeline worker（Temporal worker + K8s executor） | ✅ | ✅ |
| RBAC：worker 能管理本命名空间的 Job / Deployment / Service；任务 Pod 不挂 API token | ✅ | ✅ |
| workload 目录（可用 `catalogOverride` 替换） | 内置 | 内置或自定义 |
| Temporal | 单 Pod dev server（内存存储） | `temporal.mode=external`：官方 chart + PostgreSQL，或 Temporal Cloud |
| 对象存储 | SeaweedFS（S3 API），密钥安装时随机生成、升级时保持不变 | `storage.mode=external`：任意 S3 兼容存储 + 已有 Secret |
| 模型注册 | 对象存储里的 JSON 记录 | `modelRegistry.kind=wandb` |
| bucket | 安装后由 hook Job 自动创建 | 同左（可关） |

不包含：GPU Operator、镜像仓库、密钥管理、监控，以及 OSMO（可选的执行层，见 [osmo.md](osmo.md)）。

## Helm

```sh
# 演示（kind / k3s / 任意测试集群）
helm install pai charts/physical-ai -n physical-ai --create-namespace --wait

# 生产示例：已有 Temporal、S3、W&B，GPU 负载
helm install pai charts/physical-ai -n physical-ai --create-namespace --wait \
  --set image.repository=harbor.corp/physical-ai/pai-runtime --set image.tag=0.1.0 \
  --set profile=gpu --set workloadRegistry=harbor.corp/physical-ai \
  --set temporal.mode=external --set temporal.external.address=temporal-frontend.temporal.svc:7233 \
  --set storage.mode=external --set storage.external.endpoint=https://s3.corp --set storage.existingSecret=corp-s3 \
  --set modelRegistry.kind=wandb --set modelRegistry.wandb.apiKeySecret=wandb
```

安装完成后 `helm status pai -n physical-ai` 会打印运行流水线的命令。全部配置项见 [values.yaml](../charts/physical-ai/values.yaml)；
配置错误时 chart 直接报错并说明原因（比如外部 Temporal 没给地址、SeaweedFS 和外部 Secret 同时设置、未知的注册实现）。

升级：`helm upgrade pai charts/physical-ai -n physical-ai --reuse-values --set ...`。
卸载：`helm uninstall pai -n physical-ai`；存储密钥 Secret 带 `helm.sh/resource-policy: keep`，会保留下来，重装时沿用。

## Terraform

[infra/terraform](../infra/terraform) 是一个只依赖 helm provider 的模块，变量是常用的那几项：

```sh
cd infra/terraform
terraform init
terraform apply -var-file=examples/dev.tfvars      # 演示
terraform apply -var-file=examples/prod.tfvars     # 生产：已有 Temporal / S3 / W&B，GPU
terraform output run_rl_demo                       # 冒烟测试命令
terraform destroy
```

规则：`temporal_address` 为空就装 dev Temporal；`s3_endpoint` 为空就装 SeaweedFS；给了 `s3_endpoint` 必须给 `s3_secret_name`，
选了 `wandb` 必须给 `wandb_api_key_secret`（不满足时 plan 阶段就报错）。其他 chart 配置用 `extra_values` 透传。

## 验证过的

在本地 kind 集群上（CPU）：

- `helm install` 约 30 秒完成（含建 bucket）；RL、带策略服务的训练评测、真实 UR3 数据的飞轮三条流水线全部跑通并注册模型；
  评测用的策略服务（Deployment + Service）跑完后被回收。
- `helm upgrade --reuse-values`：存储密钥不变，存储 Pod 不重启，worker 拿到新配置，升级前的数据仍可读。
- Terraform：`fmt` / `validate` 通过；`apply` 约 17 秒；用 `terraform output run_rl_demo` 的命令跑通 RL；
  缺少 `s3_secret_name` 时 precondition 拦下；`destroy` 干净卸载。
- `helm lint` 通过；默认、外部 Temporal + 外部存储、W&B + 持久化存储三种组合的渲染结果和预期一致。

没有验证：外部 Temporal 集群、外部 S3、真实 W&B、GPU 负载（都需要对应的服务或硬件）。
