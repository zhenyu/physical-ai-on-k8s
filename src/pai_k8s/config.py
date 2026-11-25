"""Worker configuration from environment variables."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Settings:
    temporal_address: str = "localhost:7233"
    temporal_namespace: str = "default"
    task_queue: str = "pai-pipeline"
    executor: str = "local"  # local | kubernetes
    work_root: Path = Path(".pai-work")
    max_concurrent_tasks: int = 16
    k8s_namespace: str = "pai"
    k8s_storage_secret: str | None = None
    k8s_service_account: str | None = None
    k8s_storage_env: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> Settings:
        e = os.environ
        storage_env = json.loads(e.get("PAI_K8S_STORAGE_ENV", "{}"))
        if "S3_ENDPOINT_URL" in e and "S3_ENDPOINT_URL" not in storage_env:
            storage_env["S3_ENDPOINT_URL"] = e["S3_ENDPOINT_URL"]
        return cls(
            temporal_address=e.get("TEMPORAL_ADDRESS", cls.temporal_address),
            temporal_namespace=e.get("TEMPORAL_NAMESPACE", cls.temporal_namespace),
            task_queue=e.get("PAI_TASK_QUEUE", cls.task_queue),
            executor=e.get("PAI_EXECUTOR", cls.executor),
            work_root=Path(e.get("PAI_WORK_ROOT", str(cls.work_root))),
            max_concurrent_tasks=int(e.get("PAI_MAX_CONCURRENT_TASKS", cls.max_concurrent_tasks)),
            k8s_namespace=e.get("PAI_K8S_NAMESPACE", cls.k8s_namespace),
            k8s_storage_secret=e.get("PAI_K8S_STORAGE_SECRET") or None,
            k8s_service_account=e.get("PAI_K8S_TASK_SERVICE_ACCOUNT") or None,
            k8s_storage_env=storage_env,
        )
