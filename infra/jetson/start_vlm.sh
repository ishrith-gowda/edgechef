#!/bin/bash
# Start the VLM container serving an OpenAI-compatible API on port 8899.
set -e

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
VLM_REVISION="${VLM_REVISION:-2024-05-20}"
IMAGE="edgechef-vlm:latest"

mkdir -p "$HOME/data/models/huggingface"

echo "building VLM image …"
docker build \
  -f "$REPO_ROOT/infra/docker/Dockerfile.vlm" \
  -t "$IMAGE" \
  "$REPO_ROOT"

echo "starting VLM container (moondream2 @ $VLM_REVISION) …"
docker run -d \
  --gpus all \
  --name edgechef-vlm \
  -p 8899:8899 \
  -v "$REPO_ROOT/infra/scripts:/scripts:ro" \
  -v "$HOME/data/models/huggingface:/data/models/huggingface" \
  -e VLM_REVISION="$VLM_REVISION" \
  -e VLM_PORT=8899 \
  "$IMAGE" \
  python3 /scripts/vlm_server.py

echo "VLM container started — waiting for /health …"
for i in $(seq 1 24); do
  if curl -sf http://localhost:8899/health > /dev/null 2>&1; then
    echo "VLM server ready."
    exit 0
  fi
  echo "[$i/24] waiting …"
  sleep 15
done
echo "ERROR: VLM server did not become ready after 6 minutes." >&2
exit 1
