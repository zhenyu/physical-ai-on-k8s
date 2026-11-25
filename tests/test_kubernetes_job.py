"""The Job manifest a task becomes. No cluster needed."""
from __future__ import annotations

from pai_k8s.catalog import load_catalog
from pai_k8s.executors.kubernetes import KubernetesSettings, build_job, job_name
from pai_k8s.models import TaskSpec


def _job(workload: str, profile: str):
    catalog = load_catalog()
    spec = TaskSpec(run_id="run-1", step=workload, workload=workload, output_uri="s3://b/runs/run-1/x",
                    inputs={"training": "s3://b/datasets/demo"}, hyperparameters={"max_steps": "10"},
                    profile=profile, timeout_seconds=600)
    settings = KubernetesSettings(namespace="pai", storage_secret="pai-storage",
                                  storage_env={"S3_ENDPOINT_URL": "http://minio:9000"})
    return spec, build_job(spec, catalog.profile(workload, profile), catalog.runtime_image, settings)


def _containers(job):
    pod = job["spec"]["template"]["spec"]
    return {c["name"]: c for c in pod["initContainers"] + pod["containers"]}, pod


def test_cpu_job_shape():
    spec, job = _job("finetune", "cpu-mock")
    containers, pod = _containers(job)
    assert set(containers) == {"stage-in", "main", "stage-out"}
    assert job["metadata"]["name"] == job_name(spec)
    assert job["spec"]["backoffLimit"] == 0 and job["spec"]["activeDeadlineSeconds"] == 600
    assert pod["restartPolicy"] == "Never"
    main = containers["main"]
    env = {e["name"]: e["value"] for e in main["env"]}
    assert env["SM_CHANNEL_TRAINING"] == "/opt/ml/input/data/training"
    assert env["SM_MODEL_DIR"] == "/opt/ml/model" and env["SM_HP_MAX_STEPS"] == "10"
    assert main["command"][:2] == ["/bin/sh", "-c"] and "/pai/status/exit-code" in main["command"][2]
    assert "nvidia.com/gpu" not in main["resources"].get("limits", {})
    # Storage credentials only go to the staging containers, never to the workload.
    assert containers["stage-in"]["envFrom"] == [{"secretRef": {"name": "pai-storage"}}]
    assert "envFrom" not in main


def test_mounts_do_not_hide_image_code_dir():
    _, job = _job("finetune", "gpu")
    containers, _ = _containers(job)
    paths = {m["mountPath"] for m in containers["main"]["volumeMounts"]}
    assert "/opt/ml" not in paths  # /opt/ml/code from the image must stay visible
    assert {"/opt/ml/input", "/opt/ml/model", "/opt/ml/output", "/dev/shm"} <= paths


def test_gpu_profile_requests_gpus_and_targets_gpu_nodes():
    _, job = _job("finetune-n17", "gpu-4x")
    containers, pod = _containers(job)
    assert containers["main"]["resources"]["limits"]["nvidia.com/gpu"] == "4"
    assert pod["nodeSelector"]["nvidia.com/gpu.product"] == "NVIDIA-L40S"
    assert any(t["key"] == "nvidia.com/gpu" for t in pod["tolerations"])


def test_cpu_only_workload_falls_back_to_default_profile():
    _, job = _job("validate", "gpu")
    containers, _ = _containers(job)
    assert "nvidia.com/gpu" not in containers["main"]["resources"].get("limits", {})


def test_job_name_is_stable_and_dns_safe():
    a = TaskSpec(run_id="Run_1", step="SimEval", workload="simeval", output_uri="s3://b/x")
    assert job_name(a) == job_name(a)
    assert job_name(a).startswith("pai-simeval-") and len(job_name(a)) <= 63
    assert job_name(a) != job_name(TaskSpec(run_id="Run_2", step="SimEval", workload="simeval", output_uri="s3://b/x"))


def test_rendered_yaml_quotes_yaml11_booleans():
    """kubectl parses YAML 1.1: an unquoted `Y` env value would become a boolean."""
    import yaml

    from pai_k8s.cli import dump_k8s_yaml

    _, job = _job("simeval", "gpu")
    text = dump_k8s_yaml(job)
    assert "value: Y\n" not in text and 'value: "Y"' in text
    assert yaml.safe_load(text) == job
