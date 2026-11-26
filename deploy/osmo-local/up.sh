#!/bin/sh
# NVIDIA OSMO 6.2 (quick-start chart 1.2.1) on a local 3-node kind cluster, CPU only,
# plus what physical-ai-on-k8s needs to run its tasks there. Needs docker, kind, kubectl
# and Helm 4 (for --wait=legacy; with Helm 3 use --wait) on one host. Re-runnable.
# Takes ~10-20 min on a laptop; the cluster needs ~3.5 GiB of memory requests.
#
# Why each non-obvious step exists (all found by running it):
#   - KAI v0.12.10: the version OSMO 6.2/6.3 document; OSMO only supports the KAI scheduler.
#   - RuntimeClass nvidia -> runc: the quick-start platform asks for runtimeClassName
#     nvidia; without one the API server rejects every task pod on a CPU-only cluster.
#   - local registry: OSMO task pods always pull their image, so `kind load` is not enough.
#   - disable_registry_validation "localhost": OSMO checks images at submit time from the
#     service pod, where localhost:5001 is unreachable; the skip list matches the host
#     without the port.
set -eu
cd "$(dirname "$0")/../.."

CLUSTER=osmo
KCTX="kind-$CLUSTER"
OSMO=http://127.0.0.1:40480
H="Host: quick-start.osmo"
U="x-osmo-user: testuser"

kind get clusters | grep -qx "$CLUSTER" || kind create cluster --config deploy/osmo-local/kind-cluster.yaml

# Local registry at localhost:5001, reachable from the kind nodes as kind-registry:5000.
if [ "$(docker inspect -f '{{.State.Running}}' kind-registry 2>/dev/null)" != "true" ]; then
  docker rm -f kind-registry >/dev/null 2>&1 || true
  docker run -d --restart=always -p 127.0.0.1:5001:5000 --name kind-registry registry:2 >/dev/null
fi
docker network connect kind kind-registry 2>/dev/null || true
for n in $(kind get nodes --name "$CLUSTER"); do
  docker exec "$n" mkdir -p /etc/containerd/certs.d/localhost:5001
  printf '[host."http://kind-registry:5000"]\n' |
    docker exec -i "$n" cp /dev/stdin /etc/containerd/certs.d/localhost:5001/hosts.toml
done

kubectl --context "$KCTX" apply -f deploy/osmo-local/cpu-runtimeclass.yaml

helm --kube-context "$KCTX" upgrade --install kai-scheduler \
  oci://ghcr.io/nvidia/kai-scheduler/kai-scheduler --version v0.12.10 \
  --namespace kai-scheduler --create-namespace \
  --set global.nodeSelector.node_group=service \
  --set "scheduler.additionalArgs[0]=--default-staleness-grace-period=-1s" \
  --set "scheduler.additionalArgs[1]=--update-pod-eviction-condition=true" \
  --wait=legacy --timeout 10m

helm repo add osmo https://helm.ngc.nvidia.com/nvidia/osmo >/dev/null 2>&1 || true
helm repo update osmo >/dev/null
helm --kube-context "$KCTX" upgrade --install osmo osmo/quick-start --version 1.2.1 \
  --namespace osmo --create-namespace \
  --values deploy/osmo-local/quick-start-values.yaml \
  --wait=legacy --timeout 30m

curl -fsS -X PATCH -H "$H" -H "$U" -H "Content-Type: application/json" "$OSMO/api/configs/workflow" -d '{
  "configs_dict": {"credential_config": {
    "disable_registry_validation": ["registry-1.docker.io", "docker.io", "localhost"],
    "disable_data_validation": ["s3"]}},
  "description": "physical-ai-on-k8s: local kind registry"}' >/dev/null

docker build -t localhost:5001/pai-runtime:dev .
docker push localhost:5001/pai-runtime:dev

echo "OSMO $(curl -fsS -H "$H" "$OSMO/api/version")"
echo "Pool: $(curl -fsS -H "$H" -H "$U" "$OSMO/api/pool" | grep -o '"status": *"[A-Z]*"' | head -1)"
