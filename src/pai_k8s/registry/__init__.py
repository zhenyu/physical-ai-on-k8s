"""Choose a registry implementation by name (PAI_REGISTRY env: store | noop | wandb)."""
from __future__ import annotations

import os

from pai_k8s.registry.base import ModelCandidate, ModelRegistry, RegisteredModel


def get_registry(kind: str | None = None, root_uri: str | None = None) -> ModelRegistry:
    kind = kind or os.environ.get("PAI_REGISTRY", "store")
    if kind == "store":
        from pai_k8s.registry.store import ObjectStoreRegistry

        root = root_uri or os.environ.get("PAI_REGISTRY_ROOT")
        if not root:
            raise ValueError("store registry needs PAI_REGISTRY_ROOT (e.g. s3://pai-artifacts/registry)")
        return ObjectStoreRegistry(root)
    if kind == "noop":
        from pai_k8s.registry.store import NoopRegistry

        return NoopRegistry()
    if kind == "wandb":
        from pai_k8s.registry.wandb_registry import WandbRegistry

        return WandbRegistry()
    raise ValueError(f"unknown registry {kind!r}: expected store, noop or wandb")


__all__ = ["ModelCandidate", "ModelRegistry", "RegisteredModel", "get_registry"]
