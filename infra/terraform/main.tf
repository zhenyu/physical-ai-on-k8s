# One release of charts/physical-ai: worker, RBAC, workload catalog, and (unless existing
# ones are given) a dev Temporal server and an S3-compatible store.

locals {
  external_temporal = var.temporal_address != ""
  external_storage  = var.s3_endpoint != ""

  values = {
    image            = { repository = var.image_repository, tag = var.image_tag }
    workloadRegistry = var.workload_registry
    profile          = var.profile
    worker = {
      replicas           = var.worker_replicas
      maxConcurrentTasks = var.max_concurrent_tasks
    }
    temporal = {
      mode      = local.external_temporal ? "external" : "dev"
      namespace = var.temporal_namespace
      external  = { address = var.temporal_address }
    }
    storage = {
      mode           = local.external_storage ? "external" : "seaweedfs"
      bucket         = var.bucket
      existingSecret = local.external_storage ? var.s3_secret_name : ""
      external       = { endpoint = var.s3_endpoint, region = var.s3_region }
      seaweedfs = {
        persistence = {
          enabled = var.seaweedfs_persistence_size != null
          size    = coalesce(var.seaweedfs_persistence_size, "20Gi")
        }
      }
    }
    modelRegistry = {
      kind = var.model_registry
      wandb = {
        project      = var.wandb_project
        entity       = var.wandb_entity
        apiKeySecret = var.wandb_api_key_secret
      }
    }
  }
}

resource "helm_release" "physical_ai" {
  name             = var.release_name
  namespace        = var.namespace
  create_namespace = true
  chart            = "${path.module}/../../charts/physical-ai"
  values           = [yamlencode(local.values), yamlencode(var.extra_values)]
  wait             = true
  timeout          = 600

  lifecycle {
    precondition {
      condition     = !local.external_storage || var.s3_secret_name != ""
      error_message = "s3_secret_name is required when s3_endpoint is set."
    }
    precondition {
      condition     = var.model_registry != "wandb" || var.wandb_api_key_secret != ""
      error_message = "wandb_api_key_secret is required when model_registry = wandb."
    }
  }
}
