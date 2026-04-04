#!/bin/bash
# run benchmarks on jetson via ssh
# usage: ./run-benchmarks-jetson.sh

JETSON_HOST="evi@10.45.48.53"

echo "running benchmarks on jetson"
echo ""

ssh -t "$JETSON_HOST" << 'EOF'
cd ~/edgechef
source .venv/bin/activate

echo "=== system info ==="
cat /etc/nv_tegra_release
nvcc --version | head -1

echo ""
echo "=== gpu memory ==="
tegrastats --interval 1000 &
TEGRA_PID=$!
sleep 2
kill $TEGRA_PID 2>/dev/null

echo ""
echo "=== running benchmarks ==="
python3 -c "
import time
import sys
sys.path.insert(0, 'src')

print('benchmark: ring buffer')
from edgechef.utils.ring_buffer import RingBuffer

buffer = RingBuffer[str](capacity=30)
start = time.perf_counter()
for i in range(1000):
    buffer.append(f'caption {i}', float(i))
elapsed = (time.perf_counter() - start) * 1000
print(f'  1000 insertions: {elapsed:.2f}ms ({elapsed/1000:.4f}ms per op)')

print()
print('benchmark complete!')
"

EOF
