#!/bin/bash
# Start the Ollama container serving qwen2.5:1.5b on an OpenAI-compatible API (port 11434).
set -e

OLLAMA_MODEL="${OLLAMA_MODEL:-qwen2.5:1.5b}"
IMAGE="dustynv/ollama:r36.4.0"

mkdir -p "$HOME/data/models/ollama"

echo "starting Ollama container (model: $OLLAMA_MODEL) …"
docker run -d \
  --runtime nvidia \
  --network host \
  --name edgechef-llm \
  -v "$HOME/data/models/ollama:/ollama" \
  -e OLLAMA_MODELS=/ollama \
  "$IMAGE" \
  ollama serve

echo "waiting for Ollama to be ready …"
for i in $(seq 1 24); do
  if curl -sf http://localhost:11434/api/tags > /dev/null 2>&1; then
    break
  fi
  echo "[$i/24] waiting …"
  sleep 5
done

if ! curl -sf http://localhost:11434/api/tags > /dev/null 2>&1; then
  echo "ERROR: Ollama did not become ready." >&2
  exit 1
fi

echo "pulling $OLLAMA_MODEL …"
docker exec edgechef-llm ollama pull "$OLLAMA_MODEL"

echo "LLM server ready — http://localhost:11434/v1/chat/completions"
