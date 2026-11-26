variable "kubeconfig_path" {
  description = "Kubeconfig of the target cluster."
  type        = string
  default     = "~/.kube/config"
}

variable "kube_context" {
  description = "Kubeconfig context; null uses the current context."
  type        = string
  default     = null
}

variable "namespace" {
  type    = string
  default = "physical-ai"
}

variable "release_name" {
  type    = string
  default = "pai"
}

variable "image_repository" {
  description = "pai-runtime image (worker, stage-in/out, CPU tasks)."
  type        = string
  default     = "pai-runtime"
}

variable "image_tag" {
  type    = string
  default = "dev"
}

variable "profile" {
  description = "Default workload profile: cpu-mock (demo) or gpu."
  type        = string
  default     = "cpu-mock"
  validation {
    condition     = contains(["cpu-mock", "gpu"], var.profile)
    error_message = "profile must be cpu-mock or gpu."
  }
}

variable "workload_registry" {
  description = "Registry prefix of the GPU workload images ({registry} in the catalog)."
  type        = string
  default     = "registry.example.com/physical-ai"
}

variable "temporal_address" {
  description = "Existing Temporal frontend host:port. Empty: run a dev Temporal server in the release."
  type        = string
  default     = ""
}

variable "temporal_namespace" {
  type    = string
  default = "default"
}

variable "s3_endpoint" {
  description = "Existing S3-compatible endpoint. Empty: run SeaweedFS in the release."
  type        = string
  default     = ""
}

variable "s3_secret_name" {
  description = "Secret with AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY for s3_endpoint (required with s3_endpoint)."
  type        = string
  default     = ""
}

variable "s3_region" {
  type    = string
  default = "us-east-1"
}

variable "bucket" {
  type    = string
  default = "pai-artifacts"
}

variable "seaweedfs_persistence_size" {
  description = "PVC size for the in-release SeaweedFS; null keeps data in an emptyDir (lost on restart)."
  type        = string
  default     = null
}

variable "model_registry" {
  description = "store | noop | wandb"
  type        = string
  default     = "store"
}

variable "wandb_api_key_secret" {
  description = "Secret with key WANDB_API_KEY, when model_registry = wandb."
  type        = string
  default     = ""
}

variable "wandb_project" {
  type    = string
  default = "physical-ai"
}

variable "wandb_entity" {
  type    = string
  default = ""
}

variable "worker_replicas" {
  type    = number
  default = 1
}

variable "max_concurrent_tasks" {
  type    = number
  default = 16
}

variable "extra_values" {
  description = "Any further chart values (see charts/physical-ai/values.yaml), merged last."
  type        = any
  default     = {}
}
