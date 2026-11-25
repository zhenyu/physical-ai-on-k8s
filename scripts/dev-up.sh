#!/bin/sh
# Bring up the CPU dev stack on a local kind cluster and run the pipeline once.
# Needs docker, kind and kubectl on the same host. Re-runnable.
set -eu
cd "$(dirname "$0")/.."

CLUSTER=${CLUSTER:-pai}
IMAGE=${IMAGE:-pai-runtime:dev}
KCTX="kind-$CLUSTER"

kind get clusters | grep -qx "$CLUSTER" || kind create cluster --config deploy/kind/cluster.yaml --name "$CLUSTER"
docker build -t "$IMAGE" .
kind load docker-image "$IMAGE" --name "$CLUSTER"

kubectl --context "$KCTX" apply -k deploy/dev
kubectl --context "$KCTX" -n pai rollout restart deploy/pai-worker
for d in seaweedfs temporal pai-worker; do
  kubectl --context "$KCTX" -n pai rollout status "deploy/$d" --timeout=300s
done

echo "--- demo dataset + pipeline run"
kubectl --context "$KCTX" -n pai exec deploy/pai-worker -- \
  pai demo-dataset --out s3://pai-artifacts/datasets/demo --episodes 8
kubectl --context "$KCTX" -n pai exec deploy/pai-worker -- \
  pai run --dataset s3://pai-artifacts/datasets/demo --artifact-root s3://pai-artifacts "$@"
