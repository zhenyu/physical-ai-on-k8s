"""pai: developer CLI.

  pai demo-dataset --out URI           write a small LeRobot-v2-shaped dataset
  pai local-run                        whole pipeline on this machine: embedded Temporal
                                       dev server + local process executor, no cluster
  pai run --dataset URI ...            start the pipeline on a running Temporal + worker
  pai wait RUN_ID                      wait for a run and print its result
  pai render-job --workload W          print the Kubernetes Job a task would create
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import os
import dataclasses
import json
import sys
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

import yaml

from pai_k8s import storage


def write_demo_dataset(root: Path, episodes: int, robot: str = "ur3") -> None:
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "meta" / "info.json").write_text(json.dumps({
        "codebase_version": "v2.0", "robot_type": robot, "fps": 30, "total_episodes": episodes,
        "features": {"observation.state": {"shape": [7]}, "action": {"shape": [7]}}}, indent=2))
    chunk = root / "data" / "chunk-000"
    chunk.mkdir(parents=True, exist_ok=True)
    for i in range(episodes):
        (chunk / f"episode_{i:06d}.json").write_text(json.dumps(
            {"episode_index": i, "length": 120, "task": "pick the cube and place it in the bin"}))


def cmd_demo_dataset(args) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        write_demo_dataset(Path(tmp), args.episodes)
        store = storage.store_for(args.out)
        if isinstance(store, storage.S3Store):
            store.ensure_bucket(args.out)
        n = store.upload_dir(Path(tmp), args.out)
    print(f"wrote {n} files to {args.out}")


def _request(args):
    from pai_k8s.orchestration.workflows import TrainEvalRequest

    return TrainEvalRequest(
        model_name=args.model_name,
        dataset_uri=args.dataset,
        artifact_root=args.artifact_root,
        profile=args.profile,
        finetune_hyperparameters={"max_steps": str(args.max_steps), "step_sleep_seconds": "0.005"},
        eval_hyperparameters={"task_name": args.task, "num_episodes": str(args.episodes),
                              **({"report_success_rate": args.sabotage_rate} if args.sabotage_rate else {})},
        validate_hyperparameters={"min_episodes": str(args.episodes)},
        success_threshold=args.threshold,
        step_timeout_seconds=args.step_timeout,
    )


async def _execute(client, request, task_queue: str, workflow_id: str, wait: bool = True):
    from pai_k8s.orchestration.workflows import TrainEvalResult, TrainEvalWorkflow

    handle = await client.start_workflow(TrainEvalWorkflow.run, request, id=workflow_id, task_queue=task_queue,
                                         result_type=TrainEvalResult)
    print(f"started workflow {workflow_id}", file=sys.stderr)
    return await handle.result() if wait else None


def _print_result(result) -> None:
    print(json.dumps(dataclasses.asdict(result), indent=2, default=str))


def cmd_run(args) -> None:
    from temporalio.client import Client

    from pai_k8s.config import Settings

    settings = Settings.from_env()

    async def go():
        client = await Client.connect(settings.temporal_address, namespace=settings.temporal_namespace)
        return await _execute(client, _request(args), settings.task_queue,
                              args.run_id or f"pai-{uuid.uuid4().hex[:8]}", wait=not args.no_wait)

    result = asyncio.run(go())
    if result is not None:
        _print_result(result)


def cmd_wait(args) -> None:
    from temporalio.client import Client

    from pai_k8s.config import Settings
    from pai_k8s.orchestration.workflows import TrainEvalResult

    settings = Settings.from_env()

    async def go():
        client = await Client.connect(settings.temporal_address, namespace=settings.temporal_namespace)
        return await client.get_workflow_handle(args.run_id, result_type=TrainEvalResult).result()

    _print_result(asyncio.run(go()))


@contextlib.contextmanager
def _child_stdout_to_stderr():
    """The embedded Temporal dev server writes a banner to the stdout it inherits; point
    fd 1 at stderr while it starts so this command's stdout stays pure JSON."""
    sys.stdout.flush()
    saved = os.dup(1)
    os.dup2(2, 1)
    try:
        yield
    finally:
        sys.stdout.flush()
        os.dup2(saved, 1)
        os.close(saved)


def cmd_local_run(args) -> None:
    from temporalio.testing import WorkflowEnvironment

    from pai_k8s.catalog import load_catalog
    from pai_k8s.config import Settings
    from pai_k8s.executors.local import LocalProcessExecutor
    from pai_k8s.orchestration.worker import build_worker
    from pai_k8s.registry import get_registry

    root = Path(args.root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    args.dataset = args.dataset or (root / "datasets" / "demo").as_uri()
    args.artifact_root = args.artifact_root or (root / "artifacts").as_uri()
    if args.dataset.startswith("file:") and not storage.FileStore.path(args.dataset).exists():
        write_demo_dataset(storage.FileStore.path(args.dataset), 8)
    settings = Settings(task_queue="pai-local", max_concurrent_tasks=4)
    if args.executor == "osmo":
        from pai_k8s.orchestration.worker import build_executor

        env = Settings.from_env()
        env.executor = "osmo"
        executor = build_executor(env)
    else:
        executor = LocalProcessExecutor(load_catalog(), root / "work")
    registry = get_registry(args.registry, root_uri=storage.join(args.artifact_root, "registry"))

    async def go():
        with _child_stdout_to_stderr():
            env_cm = await WorkflowEnvironment.start_local(dev_server_startup_timeout=timedelta(seconds=60))
        async with env_cm as env:
            with ThreadPoolExecutor(max_workers=4) as pool:
                async with build_worker(env.client, settings, executor, registry, pool):
                    return await _execute(env.client, _request(args), settings.task_queue,
                                          args.run_id or f"pai-local-{uuid.uuid4().hex[:8]}")

    _print_result(asyncio.run(go()))


def cmd_render_job(args) -> None:
    from pai_k8s.catalog import load_catalog
    from pai_k8s.executors.kubernetes import KubernetesSettings, build_job
    from pai_k8s.models import TaskSpec

    catalog = load_catalog()
    spec = TaskSpec(run_id=args.run_id or "render", step=args.workload, workload=args.workload,
                    output_uri=f"{args.artifact_root}/runs/render/{args.workload}",
                    inputs=dict(kv.split("=", 1) for kv in args.input),
                    hyperparameters=dict(kv.split("=", 1) for kv in args.hp), profile=args.profile)
    settings = KubernetesSettings(namespace=args.namespace, storage_secret=args.storage_secret,
                                  storage_env={"S3_ENDPOINT_URL": args.s3_endpoint} if args.s3_endpoint else {})
    dump_k8s_yaml(build_job(spec, catalog.profile(args.workload, args.profile), catalog.runtime_image, settings),
                  sys.stdout)


# Strings that YAML 1.1 parsers (kubectl, go-yaml) read as booleans, while PyYAML's
# resolver leaves y/n/Y/N unquoted. `ACCEPT_EULA: Y` would reach Kubernetes as `true`.
_YAML11_BOOLISH = {"y", "n", "yes", "no", "on", "off", "true", "false"}


class _K8sDumper(yaml.SafeDumper):
    pass


def _represent_str(dumper: yaml.SafeDumper, value: str):
    style = '"' if value.lower() in _YAML11_BOOLISH else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", value, style=style)


_K8sDumper.add_representer(str, _represent_str)


def dump_k8s_yaml(obj, stream=None):
    return yaml.dump(obj, stream, Dumper=_K8sDumper, sort_keys=False)


def _pipeline_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model-name", default="gr00t-demo")
    p.add_argument("--profile", default="cpu-mock", help="workload profile: cpu-mock | gpu")
    p.add_argument("--max-steps", type=int, default=300)
    p.add_argument("--task", default="pick_and_place_ur3")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--step-timeout", type=int, default=3600)
    p.add_argument("--sabotage-rate", default=None, help="report this success rate instead of the measured one")
    p.add_argument("--run-id", default=None)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="pai")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("demo-dataset")
    p.add_argument("--out", required=True)
    p.add_argument("--episodes", type=int, default=8)
    p.set_defaults(func=cmd_demo_dataset)

    p = sub.add_parser("local-run")
    _pipeline_args(p)
    p.add_argument("--root", default=".pai-local")
    p.add_argument("--dataset", default=None)
    p.add_argument("--artifact-root", default=None)
    p.add_argument("--registry", default="store", help="store | noop | wandb")
    p.add_argument("--executor", default="local", choices=["local", "osmo"],
                   help="osmo: run tasks as OSMO workflows (PAI_OSMO_* env); needs s3:// URIs OSMO can reach")
    p.set_defaults(func=cmd_local_run)

    p = sub.add_parser("run")
    _pipeline_args(p)
    p.add_argument("--dataset", required=True)
    p.add_argument("--artifact-root", required=True)
    p.add_argument("--no-wait", action="store_true", help="start the run and return")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("wait", help="wait for a run and print its result")
    p.add_argument("run_id")
    p.set_defaults(func=cmd_wait)

    p = sub.add_parser("render-job")
    p.add_argument("--workload", required=True)
    p.add_argument("--profile", default="cpu-mock")
    p.add_argument("--namespace", default="pai")
    p.add_argument("--artifact-root", default="s3://pai-artifacts")
    p.add_argument("--input", action="append", default=[], metavar="CHANNEL=URI")
    p.add_argument("--hp", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--storage-secret", default="pai-storage")
    p.add_argument("--s3-endpoint", default="http://minio.pai.svc:9000")
    p.add_argument("--run-id", default=None)
    p.set_defaults(func=cmd_render_job)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
