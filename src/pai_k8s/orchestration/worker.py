"""pai-worker: Temporal worker hosting the pipeline workflow and its activities."""
from __future__ import annotations

import asyncio
import logging
import signal
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

from temporalio.client import Client
from temporalio.worker import Worker

from pai_k8s.catalog import load_catalog
from pai_k8s.config import Settings
from pai_k8s.executors.base import Executor
from pai_k8s.orchestration.activities import PipelineActivities
from pai_k8s.orchestration.workflows import FlywheelWorkflow, TrainEvalWorkflow
from pai_k8s.registry import ModelRegistry, get_registry


def build_executor(settings: Settings) -> Executor:
    catalog = load_catalog()
    if settings.executor == "local":
        from pai_k8s.executors.local import LocalProcessExecutor

        return LocalProcessExecutor(catalog, settings.work_root)
    if settings.executor == "kubernetes":
        from pai_k8s.executors.kubernetes import KubernetesExecutor, KubernetesSettings

        return KubernetesExecutor(catalog, KubernetesSettings(
            namespace=settings.k8s_namespace,
            storage_env=settings.k8s_storage_env,
            storage_secret=settings.k8s_storage_secret,
            service_account=settings.k8s_service_account,
        ))
    if settings.executor == "osmo":
        from pai_k8s.executors.osmo import OsmoExecutor, OsmoSettings

        if not settings.osmo_url:
            raise ValueError("PAI_EXECUTOR=osmo needs PAI_OSMO_URL")
        return OsmoExecutor(catalog, OsmoSettings(
            url=settings.osmo_url.rstrip("/"),
            pool=settings.osmo_pool,
            token=settings.osmo_token,
            dev_user=settings.osmo_dev_user,
            host_header=settings.osmo_host_header,
        ))
    raise ValueError(f"unknown executor {settings.executor!r}: expected local, kubernetes or osmo")


def build_worker(client: Client, settings: Settings, executor: Executor, registry: ModelRegistry,
                 pool: ThreadPoolExecutor) -> Worker:
    acts = PipelineActivities(executor, registry)
    return Worker(
        client,
        task_queue=settings.task_queue,
        workflows=[TrainEvalWorkflow, FlywheelWorkflow],
        activities=[acts.run_task, acts.start_service, acts.stop_service, acts.register_model],
        activity_executor=pool,
        max_concurrent_activities=settings.max_concurrent_tasks,
        # On shutdown, running tasks get this long, then see is_worker_shutdown() and hand
        # their Jobs over to the next attempt (see activities.run_task).
        graceful_shutdown_timeout=timedelta(seconds=10),
        # Heartbeats carry cancellation back to the task; the SDK default throttle (up to 60 s)
        # would keep a cancelled GPU Job alive that long.
        max_heartbeat_throttle_interval=timedelta(seconds=5),
        default_heartbeat_throttle_interval=timedelta(seconds=5),
    )


async def run_worker(settings: Settings) -> None:
    client = await Client.connect(settings.temporal_address, namespace=settings.temporal_namespace)
    with ThreadPoolExecutor(max_workers=settings.max_concurrent_tasks) as pool:
        worker = build_worker(client, settings, build_executor(settings), get_registry(), pool)
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                # As PID 1 in a container, SIGTERM is otherwise ignored until SIGKILL.
                loop.add_signal_handler(sig, lambda: asyncio.ensure_future(worker.shutdown()))
            except (NotImplementedError, RuntimeError):  # Windows event loop
                pass
        logging.info("worker on %s queue=%s executor=%s", settings.temporal_address, settings.task_queue,
                     settings.executor)
        await worker.run()
        logging.info("worker stopped")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    asyncio.run(run_worker(Settings.from_env()))


if __name__ == "__main__":
    main()
