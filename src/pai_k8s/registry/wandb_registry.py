"""Weights & Biases registry: the checkpoint becomes a W&B model artifact that references
(does not copy) the object-store location, linked into a registry collection.

Not exercised against a live W&B server yet. Needs `pip install physical-ai-on-k8s[wandb]`
and WANDB_API_KEY (and WANDB_BASE_URL for self-hosted W&B Server).

Configuration (env):
  WANDB_PROJECT              project for the registration run (default: physical-ai)
  WANDB_ENTITY               team/entity (optional)
  PAI_WANDB_REGISTRY_PATH    link target; "{name}" is replaced by the model name
                             (default: wandb-registry-model/{name})
Artifacts that reference s3:// on a non-AWS store need the same S3_ENDPOINT_URL /
AWS_* credentials in the worker environment; W&B reads them through boto3.
"""
from __future__ import annotations

import os

from pai_k8s.registry.base import ModelCandidate, RegisteredModel


class WandbRegistry:
    backend = "wandb"

    def __init__(self, project: str | None = None, entity: str | None = None, target_path: str | None = None):
        self.project = project or os.environ.get("WANDB_PROJECT", "physical-ai")
        self.entity = entity or os.environ.get("WANDB_ENTITY")
        self.target_path = target_path or os.environ.get("PAI_WANDB_REGISTRY_PATH", "wandb-registry-model/{name}")

    def register(self, candidate: ModelCandidate) -> RegisteredModel:
        import wandb

        digest = candidate.checkpoint_digest
        # Alias with the content digest makes the registration idempotent: a retry finds it.
        alias = f"digest-{digest[:12]}"
        run = wandb.init(project=self.project, entity=self.entity, job_type="register-model",
                         config={"checkpoint_uri": candidate.checkpoint_uri, **candidate.metadata})
        try:
            artifact = wandb.Artifact(name=candidate.name, type="model", metadata={
                "checkpoint_digest": digest, "metrics": candidate.metrics, "evidence": candidate.evidence,
                **candidate.metadata})
            artifact.add_reference(candidate.checkpoint_uri, checksum=True)
            run.log(dict(candidate.metrics))
            logged = run.log_artifact(artifact, aliases=[alias])
            logged.wait()
            target = self.target_path.format(name=candidate.name)
            run.link_artifact(logged, target_path=target)
            return RegisteredModel(backend=self.backend, name=candidate.name,
                                   version=logged.version or alias, reference=f"{target}:{alias}")
        finally:
            run.finish()
