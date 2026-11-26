# Design Document: Physical AI on Kubernetes

This document describes a Physical AI development platform that runs on any Kubernetes cluster: the problem it solves, the value it brings, the components it is made of, and the main design trade-offs.

## 1. Background: the Physical AI flywheel

### 1.1 What the flywheel is

A robot learns a new task from demonstrations and practice, not from hand-written programs. The hard part is that real demonstration data is scarce and expensive: a person has to operate a real robot and record each episode. The Physical AI flywheel starts from a small amount of real data, amplifies it with synthetic data and simulation, trains a model, validates it in simulation, and only then puts it on a real robot. The robot's operation then produces new data for the next turn.

![Physical AI flywheel and the platform under it](images/en/flywheel.png)

The industry usually describes the flywheel as four pillars plus an orchestration layer:

| Pillar | What it does | Typical technology |
|---|---|---|
| Synthetic data generation | Builds simulated scenes, randomizes the environment, and uses a world model to turn one demonstration into many | NVIDIA Isaac Sim, Cosmos |
| Model training | Imitation learning (learning from demonstrations), reinforcement learning (trial and error in simulation), hyperparameter search, checkpoint promotion | NVIDIA GR00T, DreamZero, Isaac Lab |
| Software-in-the-loop simulation (SIL) | Tests the model in physics simulation, runs regression tests, and blocks models that miss the bar | NVIDIA Isaac Sim, Isaac Lab Arena |
| Sim-to-real and hardware-in-the-loop (HIL) | Exports the model, ships it to robots, runs it on real hardware and sends data back | NVIDIA Jetson, RTX workstations |
| Orchestration | Chains the stages, schedules GPUs and moves data between stages; at the top, an agent can drive it in natural language | NVIDIA OSMO, workflow engines, LLM agents |

### 1.2 Why a platform is needed

Every stage of the flywheel has an existing technology. The hard part is making the flywheel turn **automatically, verifiably and at low cost**:

- Each stage uses different software, container images and GPU types, and the output of one stage has to reach the next one intact.
- A single stage runs for hours, and a failure anywhere must not force a restart from the beginning.
- A model that enters the registry must come with proof that it is the model that was evaluated and that its score is genuine. Without that, the gate means nothing.
- GPUs are expensive. Several teams and clusters have to share them, and a task must release its GPU as soon as it finishes or is cancelled.
- Robots and edge devices sit on factory and lab networks, and the platform has to be able to reach them.

### 1.3 The reference solution and its limits

AWS and NVIDIA have published a reference implementation, The Physical AI Toolchain on AWS, which covers all of the stages above and is one of the more complete public references. Every component in it is tied to an AWS managed service: SageMaker and AWS Batch for training, SageMaker Pipelines for pipelines, SageMaker Model Registry for models, S3 and FSx for storage, ECR for images, IAM for permissions. Its OSMO deployment depends on EKS, RDS and ElastiCache, and its edge plan depends on EKS Hybrid Nodes and Greengrass. It cannot run outside AWS.

This project builds the same capabilities on Kubernetes and open interfaces.

## 2. Value and goals

### 2.1 Value

| Value | Explanation |
|---|---|
| No cloud lock-in | The platform depends only on Kubernetes and S3-compatible storage. It runs in our own data centers, on any public cloud and on short-term rented GPUs, so compute can be chosen by price and availability |
| Data stays under our control | Demonstration data, model weights and evaluation records stay in our own clusters and storage, which meets data residency requirements |
| Upstream work is reused directly | The training and evaluation images published by NVIDIA and AWS run without code changes. Upstream updates can be adopted directly, with no fork to maintain |
| One platform for data center and edge | GPU clusters in the data center and devices on factory and lab networks use the same pipelines. Edge devices connect outward and need no inbound ports |
| Results can be trusted | Every registered model carries verifiable evidence: which model was evaluated, the result of every episode, and whether it met the bar |
| GPUs are used efficiently | A task holds a GPU only while it runs. After a failure, the pipeline continues from the failed step, so GPU time already spent is not wasted |

### 2.2 Goals

1. Cover every component of the reference solution (section 4 maps them one by one).
2. Depend only on Kubernetes, S3-compatible object storage and open protocols.
3. Run upstream images with no modification.
4. Use the same pipeline code from a single GPU, to data center clusters, to edge devices.
5. Reach every external dependency (workflow store, object storage, model registry, image registry, scheduling layer) through an interface, so each can be replaced by what the company already runs.

### 2.3 Scope

The platform does not re-implement image build pipelines, image registries, secret management, monitoring and alerting, or identity. It connects to the company's existing systems for these. The data collection and control software on the robot itself is also out of scope. The platform provides the interfaces on either side of it: data ingestion, model delivery and inference services.

## 3. Architecture

The platform layer shown in section 1 expands into the four layers below. Each flywheel stage appears here as either a task (runs to completion and exits) or a service (long-running).

![Architecture](images/en/architecture.png)

| Layer | Responsibility | Components |
|---|---|---|
| Control | Pipeline state, ordering, branching, retries, cancellation and history | Temporal, the pipeline worker, the model registry interface, the executor interface |
| Execution | Places a task or service on actual compute | Kubernetes executor (data center GPU clusters), OSMO executor (edge devices), local executor (development) |
| Compute | Runs the workloads | Task pods, long-running services, interactive workstations |
| Data | Passes data between stages and keeps every artifact | S3-compatible object storage; optionally a high-performance shared file system |

The layers talk to each other only through narrow interfaces, so each layer can be replaced on its own:

| Interface | What it defines | Implementations |
|---|---|---|
| Pipeline (workflow) | The step graph, gates, retry and cancellation policy | Train-and-evaluate pipeline, flywheel pipeline; more can be added |
| Executor | Run a task, abort a task, start and stop a service | Kubernetes, OSMO, local process |
| Task contract | How a workload gets its inputs, writes its outputs and reads its hyperparameters | The same directories and environment variables as SageMaker |
| Object storage | Reading and writing artifacts | Any implementation of the S3 API |
| Model registry | Recording a model that passed the gate | Object storage, Weights & Biases, others |
| Workload catalog | The image, command, resources and node selection of each workload on each hardware profile | One configuration file that can be replaced as a whole |

## 4. Components: mapping to the AWS reference solution

### 4.1 Synthetic data generation

| Capability | AWS reference solution | This platform |
|---|---|---|
| World model inference service (Cosmos 3) | A vLLM service on EKS or EC2 | A service workload: a Deployment and a Service that the pipeline starts on demand and stops after use, or that stays running |
| Video generation (Cosmos Predict: new demonstrations from text or video) | A submission script calls the service | The `generate` task reads a real dataset, calls the inference service and writes a synthetic dataset in the same format |
| Data augmentation (Cosmos Transfer: new scenes, lighting and materials for existing video) | A submission script calls the service | Another mode of the same `generate` task |
| Merging real and synthetic data | Manual step | The `merge` task renumbers episodes, merges task tables, recomputes statistics and can cap the share of synthetic data |
| Scene building and data collection in simulation (Isaac Sim) | GPU workstation with remote desktop | Interactive workstation (see 4.6); batch collection runs as an ordinary task |

### 4.2 Model training

| Capability | AWS reference solution | This platform |
|---|---|---|
| Data ingestion (Zarr, ROS bag, CSV to LeRobot) | Scripts and S3 | The `ingest` task, with one pluggable converter per raw format |
| GR00T fine-tuning (N1.6 and N1.7, one GPU or four) | SageMaker training jobs, AWS Batch | The `finetune` task runs the upstream training image as is; the hardware profile sets the GPU count |
| DreamZero fine-tuning (14B world action model, LoRA, weights merged after training) | SageMaker training job | A `finetune` variant in the workload catalog, plus a task that merges the weights |
| Isaac Lab reinforcement learning (4096 parallel environments on one GPU) | SageMaker, AWS Batch | The `rl-train` task runs the Isaac Lab image as is |
| Hyperparameter search | Built into SageMaker | The pipeline fans out several training tasks in parallel and sends the best one to evaluation |
| Multi-node distributed training | Batch multi-node with EFA networking | JobSet or Kubeflow Trainer with gang scheduling; RDMA networking |
| Training queues and quota | AWS Batch queues | An extension of the Kubernetes executor that connects to the cluster's existing queueing and quota mechanism |
| Fast reads of large datasets | FSx for Lustre | An optional shared file system volume (CephFS, JuiceFS, Lustre and similar) |

### 4.3 Simulation evaluation and model promotion

| Capability | AWS reference solution | This platform |
|---|---|---|
| Closed-loop simulation evaluation (Isaac Lab Arena) | AWS Batch | The `simeval` task runs the Arena image as is. It can load the model itself or call an inference service |
| Evaluation of reinforcement learning policies | AWS Batch | The `rl-eval` task writes results in the same format as Arena |
| Evidence validation (the score matches the per-episode records, and the evaluated model is the one to be registered) | A validation step in the pipeline | The `validate` task |
| Success-rate gate | SageMaker Pipelines condition step | A check inside the pipeline; a model below the bar ends the run |
| Model registration | SageMaker Model Registry | The model registry interface. The version is the content digest of the model, so registering the same model twice gives the same result |
| Regression testing | Triggered by hand | The same pipeline, triggered on a schedule or by a new model |

### 4.4 Deployment and edge

| Capability | AWS reference solution | This platform |
|---|---|---|
| Policy inference service (GR00T inference API) | SageMaker endpoint | A service workload that keeps the same HTTP API |
| Model export (TensorRT and similar) | Planned | The `export` task; its output is registered together with the model |
| Edge device access (Jetson, RTX workstations) | Planned: EKS Hybrid Nodes with VPN or dedicated lines | The edge device runs a lightweight Kubernetes and joins as a compute cluster that connects outward to the OSMO control plane. No VPN and no inbound ports are needed |
| Model delivery to robots | Planned: Greengrass | A service workload on the edge cluster pulls the chosen version from the model registry |
| Hardware-in-the-loop testing (HIL) | Planned | The evaluation task is scheduled onto an edge cluster connected to a real robot; its results go through the same validation and gate |

### 4.5 Orchestration

| Capability | AWS reference solution | This platform |
|---|---|---|
| Train-and-evaluate pipeline | SageMaker Pipelines | Temporal workflow |
| End-to-end flywheel pipeline | OSMO workflow (YAML) | Temporal workflow, with the train-and-evaluate pipeline as its child |
| GPU task scheduling | OSMO on EKS (depends on RDS, ElastiCache, Secrets Manager, KMS); every GPU task goes through it | Data center: the Kubernetes executor submits tasks directly. Edge: OSMO runs on any Kubernetes (PostgreSQL, Redis, S3-compatible storage) and is reached through the OSMO executor |
| Agent layer (driving robots and pipelines in natural language) | Strands Agents with Bedrock | Starting, querying and cancelling pipelines are exposed as an API and a command line, so any agent framework and any large model can call them |
| Command-line tool | `pai` | `pai`: start and query pipelines, upload data, inspect task manifests |

### 4.6 Infrastructure

| Capability | AWS reference solution | This platform |
|---|---|---|
| Object storage | S3 | Any S3-compatible storage (Ceph RGW, SeaweedFS, MinIO, cloud object stores) |
| Image registry | ECR | Any OCI registry (Harbor and similar); the prefix is set in the workload catalog |
| Image build | CodeBuild | The company's existing CI |
| Identity and permissions | IAM roles | Kubernetes ServiceAccounts and RBAC. The worker can manage tasks and services only in its own namespace, and task pods hold no cluster credentials |
| Secrets | Secrets Manager, KMS | Kubernetes Secrets, which can be backed by External Secrets or Vault |
| Network isolation | VPC, security groups | Namespaces with NetworkPolicy |
| GPU drivers and device management | AMIs with drivers preinstalled | NVIDIA GPU Operator |
| Logging and monitoring | CloudWatch | Prometheus, Grafana and a log system; pipeline state and history are in the Temporal UI |
| Interactive simulation workstation (Isaac Sim GUI) | EC2 GPU instance with remote desktop | A GPU service workload with remote desktop or WebRTC streaming |
| Infrastructure as code | Terraform, CDK | One Helm chart, plus a Terraform module that wraps it |

## 5. Core concepts

![The two pipelines](images/en/pipelines.png)

- **Pipeline**: a step graph, written in Python as a Temporal workflow. The flywheel pipeline handles data ingestion, synthetic augmentation and merging, then calls the train-and-evaluate pipeline. The train-and-evaluate pipeline handles training, evaluation, validation, the gate and registration. Imitation learning and reinforcement learning share the same train-and-evaluate pipeline with different workloads.
- **Task**: a step that runs to completion and exits. Its inputs are named data channels (storage addresses). Its output is a directory that is written back to a given storage address.
- **Service**: a long-running step that exposes an HTTP API. The pipeline starts it, waits until it is ready, passes its in-cluster address to later steps and stops it after use. It is also stopped when the pipeline fails or is cancelled.
- **Workload and hardware profile**: the workload is what to do (fine-tuning, simulation evaluation and so on). The profile is what hardware to do it on (one GPU, four GPUs, or a development profile with no GPU). Switching the profile moves the same pipeline from development to production with no change to pipeline code.

## 6. Key design decisions

### 6.1 One orchestration layer for pipelines: Temporal

The reference solution splits pipelines across two layers: SageMaker Pipelines for the steps on SageMaker, and OSMO for the GPU tasks on EKS. The reason is that SageMaker Pipelines can orchestrate only SageMaker's own jobs.

Kubernetes has no such limit, so one layer is enough. Temporal decides what runs, in what order, and what happens on failure. Where it runs is left to the executor. We chose Temporal over tools such as Argo Workflows for these reasons:

- A pipeline is ordinary code. Gates, conditional branches, child pipelines, starting and stopping services, and parallel fan-out are all language features, with no YAML dialect to learn.
- State is persisted in Temporal, so restarting or upgrading the worker does not lose a running pipeline.
- It is not tied to Kubernetes. The same pipeline can hand tasks to OSMO, to a local process, or to another execution backend later.

The cost is one more service to run. Production needs PostgreSQL for Temporal, or the managed Temporal Cloud can be used.

### 6.2 Keep the SageMaker task contract

A workload sees exactly the directories and environment variables it would see on SageMaker: inputs under `/opt/ml/input/data/<channel>`, the model written to `/opt/ml/model`, and hyperparameters passed as `SM_HP_*`. Upstream images therefore need no code changes, and upstream updates can be used directly.

Data movement happens outside the image. The task pod has one container that downloads the inputs before the workload starts and one that uploads the outputs after it ends. The workload image does not need to know which platform it runs on and does not hold storage credentials.

### 6.3 A task is an ordinary Kubernetes Job

The platform adds no custom resources and no operator, and requires no particular scheduler. For single-node tasks, the default scheduler with node selection is enough to place the task on the right GPU. The platform therefore installs on any cluster, and troubleshooting needs only kubectl.

Queueing, quota, preemption, gang scheduling and multi-cluster support will be added later as extensions of the Kubernetes executor that connect to mechanisms the cluster already has. Pipelines will not need to change.

### 6.4 Stages exchange data only through object storage

The platform does not depend on a shared file system, so a task can be scheduled on any cluster and any node, including the edge. Storage only has to offer the S3 API. When large datasets need fast reads, a training task can additionally mount a shared file system volume. That is an optimization and not a requirement.

### 6.5 The model registry, storage and scheduling layer are only interfaces

The model registry has one operation: record a model that passed the gate, with the same result if the same model is recorded again. Changing the registry means writing one new implementation, and the pipelines do not change. The same holds for object storage and the executor. The platform can therefore start with the simplest implementations and connect to the company's existing systems step by step.

### 6.6 Edge devices join through OSMO

For GPU clusters in the data center, the Kubernetes executor is enough. Queueing, quota and multi-cluster support build on it (see 6.3).

The edge is different. Robots, Jetson devices and lab workstations sit on factory and lab networks behind firewalls and NAT, and the platform cannot open a connection to their Kubernetes API. NVIDIA's open-source OSMO solves exactly this problem. The edge cluster opens the connection to the control plane, and tasks are dispatched over that connection. No VPN and no inbound ports are needed.

The platform uses OSMO through the executor interface. Steps that have to run at the edge (hardware-in-the-loop evaluation, edge inference, model delivery) go to the OSMO executor, and all other steps still go to the Kubernetes executor. Neither the pipelines nor the workload images need to change.

## 7. Reliability and trust

| Situation | Behavior |
|---|---|
| The platform itself restarts or is upgraded | Running tasks are not affected. A task's name is derived from its pipeline run and step, so after recovery the platform finds the task by name and takes it over. Progress on the GPU is not lost |
| A pipeline is cancelled | Its tasks and services are deleted at once and the GPUs are released |
| A task fails, or its configuration is invalid | The step fails immediately with the reason, with no pointless retries |
| A node fails, or a transient error occurs | The step is retried automatically; the number of attempts and the interval are configurable |
| A task cannot be scheduled, or its image cannot be pulled | The platform detects this and reports the reason instead of waiting forever |
| A step is fixed and rerun after a failure | The outputs of completed steps are in storage and can be used directly as inputs to later steps, so nothing has to be retrained |

**Chain of evidence.** After evaluation, the validation step checks that the success rate matches the per-task and per-episode records, and that the model that was evaluated (or loaded by the inference service) has the same content digest as the model to be registered. The gate accepts only numbers that passed validation. The registered version is that digest, so any registered model can be traced back to its evaluation records and its pipeline run history.

## 8. Data center and edge

![Data center and edge](images/en/deployment-modes.png)

| Scenario | How it runs |
|---|---|
| GPU clusters in the data center: training, synthetic data, simulation evaluation, inference services | Kubernetes executor; queueing, quota and multi-cluster support build on it |
| Edge devices, lab workstations and robots: hardware-in-the-loop evaluation, edge inference, model delivery | OSMO executor; the devices connect outward to the control plane |

Both scenarios use the same pipeline code and the same images. Different steps of one pipeline can run in the data center and at the edge.

## 9. Roadmap

| Phase | Content |
|---|---|
| 1. Platform skeleton | Pipelines, executors, task contract, storage, model registry interface; all flywheel stages connected end to end |
| 2. Real workloads | Run the real GR00T, Arena, Isaac Lab and Cosmos workloads; connect to the enterprise platform's storage, image registry, model registry and monitoring |
| 3. Edge | OSMO control plane, edge device access, model export and delivery, hardware-in-the-loop |
| 4. Scale | Queueing and quota, multi-cluster, hyperparameter search, multi-node training, DreamZero, interactive simulation workstation |
| 5. Agents | Start and adjust the flywheel in natural language |

Each phase builds on the interfaces of the phase before it.
