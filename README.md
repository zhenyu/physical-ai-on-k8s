# physical-ai-on-k8s

**English** | [简体中文](README.zh-CN.md)

Run the [AWS Physical AI training and evaluation pipeline](https://github.com/aws-samples/sample-the-physical-ai-toolchain-on-aws)
on **plain Kubernetes**. Temporal orchestrates the pipeline from robot demonstrations to model registration.
The default registry stores model records in object storage. A Weights & Biases (W&B) adapter is also available.
You can run the platform without SageMaker, AWS Batch, Amazon S3, ECR, Secrets Manager, or IAM.

**Current status** — All three pipelines run on CPU, locally or on Kubernetes.
The demos ingest and merge real datasets, validate evaluation results, and train a small CartPole policy.
CPU stand-ins simulate GR00T, Isaac Lab Arena, and Cosmos. The GPU workload definitions are in place,
but the GPU pipelines have not been tested on Kubernetes.

Read the [platform design](docs/design.en.md) for the architecture. The [demo results](docs/demo.md),
[GPU workload guide](docs/gpu-workloads.md), and [GPU estimates](docs/gpu-resource-estimate.md) are in Chinese.

## Run locally

Use Python 3.12 and [uv](https://docs.astral.sh/uv/) to run the reinforcement learning demo without a cluster.

```sh
uv venv --python 3.12
uv pip install -e ".[dev]"
source .venv/bin/activate  # PowerShell users can run .\.venv\Scripts\Activate.ps1
pai local-run --pipeline rl
```

To run the full pipeline, set `UPSTREAM` to the path of a local checkout of the AWS sample linked above.

```sh
pai local-run --pipeline flywheel \
  --raw-zip "$UPSTREAM/training/data/ur3_episodes_001_027.zip" \
  --max-episodes 3 --serve-policy
```

`pai local-run` starts a Temporal development server and writes only the JSON result to stdout.
Run `pytest` to test the project, including all three pipelines end to end.

## Pipelines

| Command | What it runs |
|---|---|
| `pai local-run --pipeline flywheel --raw-zip ur3_episodes_001_027.zip` | Convert UR3 teleoperation data to LeRobot, augment it, then train and evaluate a model |
| `pai local-run --pipeline train-eval --serve-policy` | Train a policy, start an inference service, and evaluate the policy through its HTTP API |
| `pai local-run --pipeline rl` | Train a reinforcement learning policy and evaluate it in replay episodes |

All three paths validate the results and register the model only if it meets the success threshold.
`FlywheelWorkflow` calls `TrainEvalWorkflow` as a child workflow. The latter follows the upstream SageMaker pipeline
and also supports reinforcement learning.

```text
FlywheelWorkflow
  Ingest → Generate → Merge → TrainEvalWorkflow

TrainEvalWorkflow
  FineTune → [PolicyServer] → SimEval → Validate → SuccessGate → Register
  rl-train → rl-eval                  → Validate → SuccessGate → Register
```

### Task execution

An executor runs each task as a Kubernetes Job, a local process, or an OSMO workflow.
On Kubernetes, each Job handles three stages.

| Container | Responsibility |
|---|---|
| Init (`stage-in`) | Download each input channel to `/opt/ml/input/data/<channel>` |
| Main | Run the workload image with `SM_CHANNEL_*` and `SM_HP_*` environment variables |
| Sidecar (`stage-out`) | Wait for the main container to exit, then upload `/opt/ml/model` to `output_uri` |

For long-running workloads such as policy inference, the Kubernetes executor creates a Deployment and a Service.
Once the service is ready, the workflow passes its address to downstream steps and stops it after use,
including when the workflow fails or is canceled.

- **Workload compatibility** — The [task contract](src/pai_k8s/contract.py) follows SageMaker directory and environment
  variable conventions so upstream NVIDIA and AWS training and evaluation images can run unchanged.
- **Storage** — Set `S3_ENDPOINT_URL` to an S3-compatible service such as SeaweedFS, Ceph RGW, MinIO, or Garage.
  Local runs also support `file://` URIs.
- **Scheduling** — Single-node Jobs use the default Kubernetes scheduler. OSMO adds multi-cluster scheduling,
  quotas, and preemption.
- **Recovery** — Job and service names derive from the run and step IDs. After a worker restart, a retry takes
  over the running Job. Cancellation deletes the resources to free GPUs. Both cases have been tested on a cluster.
- **Model verification** — The validation step checks the success rate against per-task and per-episode records.
  It also verifies that the evaluated or served checkpoint matches the registration candidate by content digest.
  That digest becomes the registered model version.

## Install on Kubernetes

The Helm chart installs the worker, RBAC rules, workload catalog, Temporal, and object storage with demo defaults.
Production deployments can use existing services.

```sh
helm install pai charts/physical-ai -n physical-ai --create-namespace --wait
```

You can also deploy the chart with Terraform.

```sh
terraform -chdir=infra/terraform init
terraform -chdir=infra/terraform apply -var-file=examples/dev.tfvars
```

Run the pipelines from the worker. For the local upload command, set `S3_ENDPOINT_URL` to the cluster's
object storage endpoint and make sure the UR3 archive is in the current directory.

```sh
W="kubectl -n physical-ai exec deploy/pai-physical-ai-worker --"
$W pai run --pipeline rl --artifact-root s3://pai-artifacts --run-id rl-1
pai upload-raw --zip ur3_episodes_001_027.zip --episodes 3 --out s3://pai-artifacts/raw/ur3
$W pai run --pipeline flywheel --raw s3://pai-artifacts/raw/ur3 --serve-policy --artifact-root s3://pai-artifacts --run-id fly-1
kubectl -n physical-ai port-forward svc/pai-physical-ai-temporal 8233  # Temporal UI
```

- Run `helm status pai -n physical-ai` to see the deployment instructions again.
- Use [scripts/dev-up.sh](scripts/dev-up.sh) for a local kind demo.
- Preview a GPU Job manifest with `pai render-job --workload simeval --profile gpu`.
- See the [installation guide](docs/install.md) for production settings, upgrades, removal, and verification results.

## Optional OSMO execution

Set `PAI_EXECUTOR=osmo` to submit each task as an OSMO workflow. Temporal still controls the pipeline.
OSMO handles cluster placement, GPU quotas, preemption, and interactive debugging. Edge clusters behind NAT
can connect outbound to the OSMO control plane. The OSMO executor does not run service workloads.
See the [OSMO guide](docs/osmo.md).

## Model registry

`ModelRegistry.register(candidate) -> RegisteredModel` is idempotent for a given checkpoint digest.
Set `PAI_REGISTRY` to `store` (default), `noop`, or `wandb`. The W&B adapter records the checkpoint as a
reference artifact and links it to the registry. **The adapter has not been tested against a live W&B instance.**

## Mapping to the AWS reference implementation

| AWS reference | Kubernetes implementation | Status |
|---|---|---|
| Zarr to LeRobot ingestion | `ingest` | Uses the upstream converter |
| Cosmos world model generation | `generate` + `cosmos-server` | CPU stand-in. GPU client pending |
| GR00T fine-tuning on SageMaker or Batch | `finetune` | CPU stand-in. GPU profile targets the upstream image |
| GR00T SageMaker endpoint | `policy-server` service | CPU stand-in with the same HTTP API |
| Isaac Lab Arena evaluation, validation, gating, registration | `simeval` + `validate` + workflow | CPU evaluation stand-in with real validation |
| Isaac Lab reinforcement learning | `rl-train` + `rl-eval` | CartPole on CPU. GPU profile targets the upstream image |
| SageMaker Pipelines | Temporal workflows | |
| SageMaker Model Registry | `ModelRegistry` interface | |
| OSMO on EKS | `OsmoExecutor` + local OSMO | [OSMO setup](docs/osmo.md) |
| Amazon S3 and ECR | Any S3-compatible storage and container registry | |
| Terraform infrastructure | Helm chart and Terraform module | [Installation guide](docs/install.md) |
| IAM, Secrets Manager, CloudWatch | Outside the scope of this repository | |

## Repository layout

```text
src/pai_k8s/
  contract.py              Task directories and environment variables
  workloads.yaml           Job and service profiles, images, commands, resources, node selectors
  catalog.py, storage.py, lerobot.py, digest.py
  executors/
    kubernetes.py          Jobs, Deployments, Services, recovery, failure diagnostics
    local.py               Local subprocesses and services on available ports
    osmo.py                NVIDIA OSMO workflows
  orchestration/
    workflows.py           TrainEvalWorkflow and FlywheelWorkflow
    activities.py          Task execution, service lifecycle, registration, cancellation
    worker.py              pai-worker
  registry/                ModelRegistry implementations (store, noop, wandb)
  runtime/task_cli.py      pai-task stage-in and stage-out
  tasks/
    ingest_zarr.py         Zarr teleoperation data to LeRobot v2 via the converter in vendor/
    mock_generate.py       CPU stand-in for Cosmos Transfer
    merge_datasets.py      Renumber episodes, merge task tables, recompute statistics
    mock_finetune.py       GR00T fine-tuning stand-in
    mock_policy_server.py  GR00T HTTP stand-in (/ping, /invocations, /info)
    mock_simeval.py        Arena stand-in with optional policy_server_url
    rl_train.py, rl_eval.py, cartpole.py   Small RL demo in place of Isaac Lab
    validate.py            Evaluation evidence checks
charts/physical-ai/        Helm chart
infra/terraform/           Terraform wrapper for the chart
deploy/                    kind configuration and local OSMO setup
docs/                      Architecture, demos, installation, GPU sizing, OSMO
```

## Remaining work

- Implement the Cosmos GPU client and Isaac Lab evaluation script, add `checkpoint_digest` to Arena metrics,
  and test the [GPU workloads](docs/gpu-workloads.md) on Kubernetes.
- Add multi-node distributed training with JobSet or PyTorchJob and gang scheduling.
- Verify the chart against external production services, including Temporal with PostgreSQL, S3, and W&B.

## License

This project is licensed under the [Apache License 2.0](LICENSE).
The [Zarr to LeRobot converter](src/pai_k8s/tasks/vendor/convert_zarr_to_lerobot.py) comes from the AWS sample
and retains its original copyright notice.
