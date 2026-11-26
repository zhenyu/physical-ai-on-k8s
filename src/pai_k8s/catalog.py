"""Workload catalog: maps (workload, profile) to an image, command and resources."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class WorkloadProfile:
    workload: str
    profile: str
    image: str
    command: list[str]
    resources: dict[str, dict[str, str]] = field(default_factory=dict)
    node_selector: dict[str, str] = field(default_factory=dict)
    tolerations: list[dict[str, Any]] = field(default_factory=list)
    shm_size: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    kind: str = "job"  # job | service
    port: int | None = None
    health_path: str = "/"

    @property
    def gpus(self) -> int:
        limits = self.resources.get("limits", {})
        return int(limits.get("nvidia.com/gpu", 0))


class Catalog:
    def __init__(self, data: dict[str, Any]):
        self.runtime_image: str = data["runtime_image"]
        self.registry: str = data.get("registry", "")
        self._workloads: dict[str, Any] = data["workloads"]

    def _fill(self, value: str) -> str:
        return value.format_map({"runtime_image": self.runtime_image, "registry": self.registry})

    def workloads(self) -> list[str]:
        return sorted(self._workloads)

    def profiles(self, workload: str) -> list[str]:
        return sorted(self._workloads[workload]["profiles"])

    def profile(self, workload: str, profile: str) -> WorkloadProfile:
        if workload not in self._workloads:
            raise KeyError(f"unknown workload {workload!r}; known: {self.workloads()}")
        profiles = self._workloads[workload]["profiles"]
        name = profile if profile in profiles else "default"
        if name not in profiles:
            raise KeyError(f"workload {workload!r} has no profile {profile!r} (and no default); "
                           f"known: {sorted(profiles)}")
        p = profiles[name]
        w = self._workloads[workload]
        kind = p.get("kind", w.get("kind", "job"))
        if kind not in ("job", "service"):
            raise ValueError(f"workload {workload!r}: kind must be job or service, not {kind!r}")
        port = p.get("port", w.get("port"))
        if kind == "service" and not port:
            raise ValueError(f"service workload {workload!r} needs a port")
        return WorkloadProfile(
            workload=workload,
            profile=name,
            image=self._fill(p["image"]),
            command=[self._fill(c) for c in p["command"]],
            resources={k: {rk: str(rv) for rk, rv in v.items()} for k, v in p.get("resources", {}).items()},
            node_selector=dict(p.get("node_selector", {})),
            tolerations=list(p.get("tolerations", [])),
            shm_size=p.get("shm_size"),
            env={k: str(v) for k, v in p.get("env", {}).items()},
            kind=kind,
            port=int(port) if port else None,
            health_path=p.get("health_path", w.get("health_path", "/")),
        )


def load_catalog(path: str | Path | None = None, runtime_image: str | None = None) -> Catalog:
    path = path or os.environ.get("PAI_CATALOG")
    if path:
        data = yaml.safe_load(Path(path).read_text())
    else:
        data = yaml.safe_load(resources.files("pai_k8s").joinpath("workloads.yaml").read_text())
    image = runtime_image or os.environ.get("PAI_RUNTIME_IMAGE")
    if image:
        data["runtime_image"] = image
    if os.environ.get("PAI_REGISTRY"):
        data["registry"] = os.environ["PAI_REGISTRY"]
    return Catalog(data)
