# Existing platform services; GPU workloads. Create the Secrets first (secret management is
# out of scope for this module): corp-s3 (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY),
# wandb (WANDB_API_KEY).
kubeconfig_path   = "~/.kube/prod"
kube_context      = "gpu-cluster"
namespace         = "physical-ai"
image_repository  = "harbor.corp/physical-ai/pai-runtime"
image_tag         = "0.1.0"
profile           = "gpu"
workload_registry = "harbor.corp/physical-ai"

temporal_address = "temporal-frontend.temporal.svc:7233"
s3_endpoint      = "https://s3.corp"
s3_secret_name   = "corp-s3"
bucket           = "physical-ai-artifacts"

model_registry       = "wandb"
wandb_api_key_secret = "wandb"
wandb_entity         = "robotics"

worker_replicas = 2
