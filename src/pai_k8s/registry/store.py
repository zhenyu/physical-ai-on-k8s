"""Registry backed by object storage: <root>/<name>/<digest12>.json. No extra service."""
from __future__ import annotations

from dataclasses import asdict

from pai_k8s import storage
from pai_k8s.registry.base import ModelCandidate, RegisteredModel


class ObjectStoreRegistry:
    backend = "store"

    def __init__(self, root_uri: str):
        self.root_uri = root_uri

    def register(self, candidate: ModelCandidate) -> RegisteredModel:
        version = candidate.checkpoint_digest[:12]
        uri = storage.join(self.root_uri, candidate.name, f"{version}.json")
        if not storage.store_for(uri).exists(uri):  # idempotent on retry
            storage.write_json(uri, {"candidate": asdict(candidate), "status": "pending_approval"})
        return RegisteredModel(backend=self.backend, name=candidate.name, version=version, reference=uri)


class NoopRegistry:
    backend = "noop"

    def register(self, candidate: ModelCandidate) -> RegisteredModel:
        return RegisteredModel(backend=self.backend, name=candidate.name,
                               version=candidate.checkpoint_digest[:12], reference="", status="not_recorded")
