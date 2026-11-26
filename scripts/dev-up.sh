#!/bin/sh
# CPU demo on a local kind cluster: create the cluster, build the image, install the
# Helm chart, run the RL and served train-eval pipelines. Needs docker, kind, kubectl,
# helm (4, or 3 with --wait instead of --wait=legacy). Re-runnable.
set -eu
cd "$(dirname "$0")/.."

CLUSTER=${CLUSTER:-pai}
NS=${NS:-physical-ai}
IMAGE=${IMAGE:-pai-runtime:dev}
KCTX="kind-$CLUSTER"

kind get clusters | grep -qx "$CLUSTER" || kind create cluster --config deploy/kind/cluster.yaml --name "$CLUSTER"
docker build -t "$IMAGE" .
kind load docker-image "$IMAGE" --name "$CLUSTER"

helm --kube-context "$KCTX" upgrade --install pai charts/physical-ai --namespace "$NS" --create-namespace \
  --set image.repository="${IMAGE%:*}" --set image.tag="${IMAGE#*:}" --wait=legacy --timeout 10m
kubectl --context "$KCTX" -n "$NS" rollout restart deploy/pai-physical-ai-worker
kubectl --context "$KCTX" -n "$NS" rollout status deploy/pai-physical-ai-worker --timeout=300s

W="kubectl --context $KCTX -n $NS exec deploy/pai-physical-ai-worker --"
echo "--- RL pipeline"
$W pai run --pipeline rl --artifact-root s3://pai-artifacts
echo "--- train-eval with a policy server"
$W pai demo-dataset --out s3://pai-artifacts/datasets/demo
$W pai run --pipeline train-eval --serve-policy --dataset s3://pai-artifacts/datasets/demo \
  --artifact-root s3://pai-artifacts "$@"
