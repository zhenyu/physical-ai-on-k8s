# 用 NVIDIA OSMO 作为执行层

Temporal 负责流水线（做什么、按什么顺序、失败了怎么办），OSMO 负责 GPU 平台（在哪个集群跑、能不能抢到卡）。
两者通过 `OsmoExecutor` 连接：流水线代码不变，`PAI_EXECUTOR=osmo` 时每个 task 变成一个 OSMO workflow。

```
Temporal: TrainEvalWorkflow ── run_task activity ── OsmoExecutor
                                                       │ REST: submit / get / cancel
                                                       ▼
OSMO 控制面 ── WebSocket（计算集群主动连）── backend-operator ── KAI ── task pod
                                                                   (osmo-ctrl + 工作负载镜像)
```

## 一个 task 怎么变成 OSMO workflow

见 [src/pai_k8s/executors/osmo.py](../src/pai_k8s/executors/osmo.py)。

| task | OSMO workflow |
|---|---|
| 每个输入 channel 的 URI | `inputs: - url:`，osmo-ctrl 下载到 `{{input:N}}`（按 channel 名排序编号） |
| `output_uri` | `outputs: - url:`，osmo-ctrl 把 `{{output}}` 整个上传 |
| 镜像、命令 | 原样使用；外面包一段注入的入口脚本（`files:`），把 `{{input:N}}` 链接到 `/opt/ml/input/data/<channel>`，导出 `SM_*` 变量，结束后把 `/opt/ml/model` 复制到 `{{output}}/model` |
| 资源 | `resources.default`：cpu（取整核）、memory（不低于 1Gi）、storage、gpu；有 GPU 时 `platform: gpu` |
| (run, step) | workflow 名 `pai-<step>-<hash>`；重试的 activity 按名称找到已有的 workflow 并接管，不会重复提交 |
| 取消 | workflow 被取消时 `POST /api/workflow/<name>/cancel` |

工作负载镜像在 K8s executor 和 OSMO executor 下完全一样，不需要知道自己跑在哪里。

## 本地跑（kind，CPU）

```sh
deploy/osmo-local/up.sh          # kind 集群 osmo + KAI + OSMO 6.2 quick-start + 本地镜像仓库
kubectl --context kind-osmo -n osmo port-forward svc/localstack-s3 4566:4566 &   # 让 worker 能读写 S3

export AWS_ACCESS_KEY_ID=test AWS_SECRET_ACCESS_KEY=test S3_ENDPOINT_URL=http://127.0.0.1:4566
export PAI_OSMO_URL=http://127.0.0.1:40480 PAI_OSMO_HOST_HEADER=quick-start.osmo PAI_OSMO_DEV_USER=testuser
export PAI_RUNTIME_IMAGE=localhost:5001/pai-runtime:dev
pai demo-dataset --out s3://osmo/pai/datasets/demo
pai local-run --executor osmo --dataset s3://osmo/pai/datasets/demo --artifact-root s3://osmo/pai
```

OSMO UI：浏览器访问需要 `quick-start.osmo` 解析到 127.0.0.1（hosts 文件），或者用 `kubectl port-forward`。

## 生产环境的区别

- 认证：`PAI_OSMO_TOKEN`（OSMO access token，换取 JWT），不用 `PAI_OSMO_DEV_USER`。
- 对象存储：OSMO 要有该存储 endpoint 的数据凭据（`osmo credential set`），worker 也要能访问同一个存储。
- 镜像：放在 OSMO 能校验的仓库里，不需要关闭 registry 校验。
- 版本：本地用的是 OSMO 6.2（NGC 上最新的 quick-start chart）；生产用 6.3.1（`service` + `backend-operator` 两个 chart）。
  用到的 4 个接口（提交、按名称查询列表、查询、取消）在 6.2、6.3、main 上签名一致。

## 在本地部署时踩到的坑（都已经处理）

1. **main 分支的 chart 配不上已发布的镜像**：main 的统一 `osmo` chart 调用了 `identity-bootstrap` 命令，
   而 `nvcr.io/nvidia/osmo/service:latest` 里没有。要用正式发布的 chart 版本。
2. **OSMO 只支持 KAI 调度器**（`kb_objects.py` 里的分发函数），而且文档对应的是 KAI v0.12.x。
3. **CPU 集群上任务 Pod 被拒**：quick-start 的默认 platform 要求 `runtimeClassName: nvidia`。
   本地用 [cpu-runtimeclass.yaml](../deploy/osmo-local/cpu-runtimeclass.yaml) 把它映射到 runc。
4. **任务内存最少 1Gi**：osmo-ctrl 边车申请 1Gi，而它的上限取的是任务内存。`OsmoExecutor` 会自动把内存提到下限。
5. **任务镜像总是重新拉取**：`kind load` 不够用，要有镜像仓库。
6. **提交时会校验镜像**，校验是在 OSMO 服务的 Pod 里做的；免校验列表按**主机名（不含端口）**匹配，所以写 `localhost`，不是 `localhost:5001`。
7. **Helm 4 默认的等待策略会卡在 KAI 的自定义资源上**：用 `--wait=legacy`。
