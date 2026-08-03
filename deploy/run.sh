#!/usr/bin/env bash
#
# (Re)starts the prod-rag container on this EC2 host, pointed at the
# persistent data directories created by setup-ec2.sh. Safe to re-run —
# stops/removes any previous container before starting the new one.
#
# Run manually on the box, or invoked over SSH by the deploy step of the
# GitHub Actions workflow.

set -euo pipefail

IMAGE="${IMAGE:-ghcr.io/OWNER/prod-rag:latest}"   # override: IMAGE=... ./run.sh
CONTAINER_NAME="prod-rag"
MOUNT_POINT="/mnt/prod-rag-data"
ENV_FILE="${ENV_FILE:-$HOME/.env}"                 # chmod 600, never in git
PORT="${PORT:-8000}"

echo "== Pulling $IMAGE =="
docker pull "$IMAGE"

echo "== Stopping previous container (if any) =="
docker stop "$CONTAINER_NAME" 2>/dev/null || true
docker rm "$CONTAINER_NAME" 2>/dev/null || true

echo "== Starting $CONTAINER_NAME =="
docker run -d \
    --name "$CONTAINER_NAME" \
    --restart unless-stopped \
    --env-file "$ENV_FILE" \
    -v "$MOUNT_POINT/chroma:/app/chroma" \
    -v "$MOUNT_POINT/logs:/app/logs" \
    -p "$PORT:8000" \
    "$IMAGE"

echo "== Waiting for health check =="
for _ in $(seq 1 15); do
    status=$(docker inspect --format='{{.State.Health.Status}}' "$CONTAINER_NAME" 2>/dev/null || echo "starting")
    echo "  status: $status"
    [ "$status" = "healthy" ] && break
    sleep 2
done

docker ps --filter "name=$CONTAINER_NAME"
