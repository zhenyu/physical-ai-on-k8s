locals {
  fullname = strcontains(var.release_name, "physical-ai") ? var.release_name : "${var.release_name}-physical-ai"
  exec     = "kubectl -n ${var.namespace} exec deploy/${local.fullname}-worker --"
}

output "namespace" {
  value = helm_release.physical_ai.namespace
}

output "temporal_address" {
  value = local.external_temporal ? var.temporal_address : "${local.fullname}-temporal.${var.namespace}.svc:7233"
}

output "artifact_root" {
  value = "s3://${var.bucket}"
}

output "run_rl_demo" {
  description = "Smoke test: RL train -> eval -> validate -> register."
  value       = "${local.exec} pai run --pipeline rl --artifact-root s3://${var.bucket} --run-id rl-1"
}

output "run_flywheel" {
  description = "After uploading raw Zarr episodes with `pai upload-raw`."
  value       = "${local.exec} pai run --pipeline flywheel --raw s3://${var.bucket}/raw/ur3 --serve-policy --artifact-root s3://${var.bucket} --run-id fly-1"
}
