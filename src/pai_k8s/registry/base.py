"""Model registry interface. The pipeline only ever talks to ModelRegistry.

Implementations: "store" (JSON records in object storage, default), "noop", "wandb".
Adding MLflow or an in-house registry means one more class with register().
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class ModelCandidate:
    """A checkpoint that passed validation and the gate."""

    name: str
    checkpoint_uri: str
    checkpoint_digest: str
    metrics: dict[str, Any] = field(default_factory=dict)
    # Where the evidence lives: evaluation output, validation receipt, training metadata...
    evidence: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass
class RegisteredModel:
    backend: str
    name: str
    version: str
    reference: str
    status: str = "pending_approval"


class ModelRegistry(Protocol):
    backend: str

    def register(self, candidate: ModelCandidate) -> RegisteredModel:
        """Record the candidate. Must be idempotent for the same checkpoint digest:
        a retried activity must not create a second version."""
        ...
