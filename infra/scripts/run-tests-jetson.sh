#!/bin/bash
# run tests on jetson via ssh
# usage: ./run-tests-jetson.sh [test-path]

JETSON_HOST="evi@10.45.48.53"
TEST_PATH="${1:-tests/}"

echo "running tests on jetson: $TEST_PATH"
echo ""

ssh -t "$JETSON_HOST" << EOF
cd ~/edgechef
source .venv/bin/activate
pytest $TEST_PATH -v
EOF
