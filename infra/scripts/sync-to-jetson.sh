#!/bin/bash
# sync local changes to jetson for rapid iteration
# usage: ./sync-to-jetson.sh [jetson-ip]

JETSON_HOST="${1:-evi@10.45.48.53}"
REMOTE_PATH="~/edgechef"

echo "syncing to $JETSON_HOST:$REMOTE_PATH"

# sync source, tests, configs (exclude large/generated files)
rsync -avz --progress \
    --exclude='.git' \
    --exclude='__pycache__' \
    --exclude='*.pyc' \
    --exclude='.venv' \
    --exclude='venv' \
    --exclude='.mypy_cache' \
    --exclude='.pytest_cache' \
    --exclude='.ruff_cache' \
    --exclude='*.egg-info' \
    --exclude='dist' \
    --exclude='build' \
    --exclude='htmlcov' \
    --exclude='.coverage' \
    --exclude='models' \
    --exclude='data' \
    --exclude='logs' \
    --exclude='.env' \
    --exclude='*.engine' \
    --exclude='*.onnx' \
    --exclude='*.pt' \
    ./src ./tests ./configs ./notebooks ./infra \
    "$JETSON_HOST:$REMOTE_PATH/"

echo "sync complete!"
echo ""
echo "to run tests on jetson:"
echo "  ssh $JETSON_HOST"
echo "  cd edgechef && source .venv/bin/activate"
echo "  pytest tests/ -v"
