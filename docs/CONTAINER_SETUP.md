# Container Setup Guide for Jetson Orin Nano

**Objective:** Install and verify VLM and LLM containers on Jetson for EdgeChef.

**Time:** ~2-3 hours  
**Prerequisites:** Jetson with JetPack 6.x, CUDA 12.x, Docker, 64GB+ storage

---

## Quick Start

```bash
# SSH to Jetson
ssh evi@10.45.48.53

# Navigate to repo
cd ~/edgechef

# Run the setup scripts (see below for manual steps)
```

---

## Step 1: Pre-Container Setup

### 1.1 Verify Docker and NVIDIA Runtime

```bash
# Check Docker is installed
docker --version

# Check NVIDIA runtime is available
docker info | grep -i nvidia

# If NVIDIA runtime not found, configure it:
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

### 1.2 Create Model Directories

```bash
# On Jetson
mkdir -p ~/edgechef/models/vlm
mkdir -p ~/edgechef/models/llm
mkdir -p ~/edgechef/data/test_images
mkdir -p ~/edgechef/logs

# Verify
ls -la ~/edgechef/models/
```

### 1.3 Set Disk Space

Check you have at least 64GB free:

```bash
df -h

# Should show something like:
# /dev/nvme0n1p1      235G  120G  115G  51% /
```

---

## Step 2: Setup VLM Container

### 2.1 Pull VLM Image

```bash
# Pull Jetson AI Lab NanoVLM container
docker pull dustynv/nano_llm:r36.2.0

# Verify
docker images | grep nano_llm
```

**Expected output:**
```
REPOSITORY           TAG        IMAGE ID      SIZE
dustynv/nano_llm     r36.2.0    abc123def456  2.5GB
```

### 2.2 Create VLM Run Script

Create `~/edgechef/infra/jetson/run-vlm.sh`:

```bash
#!/bin/bash
# Start VLM container on port 8899

docker run -it --rm \
  --runtime nvidia \
  --network host \
  --gpus all \
  -v ~/edgechef/models/vlm:/models \
  -v ~/edgechef/data:/data \
  -e "CUDA_VISIBLE_DEVICES=0" \
  dustynv/nano_llm:r36.2.0 \
  python3 -m nano_llm.chat --api --host 0.0.0.0 --port 8899 --model nanovlm
```

Make it executable:
```bash
chmod +x ~/edgechef/infra/jetson/run-vlm.sh
```

### 2.3 Test VLM Container

**Terminal 1: Start VLM**

```bash
cd ~/edgechef
./infra/jetson/run-vlm.sh
```

**Expected output:**
```
NanoVLM server starting...
Loading model: nanovlm
Listening on http://0.0.0.0:8899
Ready for inference
```

**Terminal 2: Test VLM Endpoint**

```bash
# Wait 30 seconds for container to fully start

# Test the endpoint
curl http://localhost:8899/v1/models

# Should return:
# {"object":"list","data":[{"id":"nanovlm","object":"model"}]}
```

### 2.4 Monitor VLM Performance

```bash
# Open another terminal and watch GPU memory
watch -n 1 nvidia-smi

# Check container stats
docker stats --no-stream
```

**Acceptance Criteria:**
- ✅ Container running (`docker ps` shows nano_llm)
- ✅ Endpoint responds to `/v1/models`
- ✅ GPU memory < 3GB
- ✅ No errors in logs

---

## Step 3: Setup LLM Container

### 3.1 Pull LLM Image

```bash
# Pull TensorRT-LLM container
docker pull dustynv/tensorrt_llm:r36.2.0

# Verify
docker images | grep tensorrt_llm
```

**Expected output:**
```
REPOSITORY              TAG        IMAGE ID      SIZE
dustynv/tensorrt_llm    r36.2.0    xyz789abc123  3.8GB
```

### 3.2 Create LLM Run Script

Create `~/edgechef/infra/jetson/run-llm.sh`:

```bash
#!/bin/bash
# Start LLM container on port 8000
# Using Qwen2.5-1.5B-Instruct INT4

docker run -it --rm \
  --runtime nvidia \
  --network host \
  --gpus all \
  -v ~/edgechef/models/llm:/models \
  -v ~/edgechef/data:/data \
  -e "CUDA_VISIBLE_DEVICES=0" \
  -e "TRT_LLM_BATCH_SIZE=1" \
  dustynv/tensorrt_llm:r36.2.0 \
  python3 -m tensorrt_llm.tools.chat \
    --model-path /models/qwen2.5-1.5b-instruct \
    --max-tokens 256 \
    --api \
    --host 0.0.0.0 \
    --port 8000
```

Make it executable:
```bash
chmod +x ~/edgechef/infra/jetson/run-llm.sh
```

### 3.3 Download and Convert LLM Model

The LLM container needs the Qwen model in TensorRT format:

```bash
# SSH to Jetson (if not already there)
ssh evi@10.45.48.53

# Start container in interactive mode
docker run -it --rm \
  --runtime nvidia \
  --gpus all \
  -v ~/edgechef/models/llm:/models \
  dustynv/tensorrt_llm:r36.2.0 \
  bash

# Inside container:
# Download Qwen model
huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct \
  --local-dir /models/qwen2.5-1.5b-instruct \
  --resume-download

# Convert to TensorRT INT4
trtllm-build \
  --checkpoint_dir /models/qwen2.5-1.5b-instruct \
  --output_dir /models/qwen2.5-1.5b-instruct-trt \
  --gpt_attention_plugin float16 \
  --quantization int4_weight_only

# Exit container
exit
```

### 3.4 Test LLM Container

**Terminal 1: Start LLM**

```bash
cd ~/edgechef
./infra/jetson/run-llm.sh
```

**Expected output:**
```
TensorRT-LLM server starting...
Loading model: Qwen2.5-1.5B-Instruct
Model loaded successfully
Listening on http://0.0.0.0:8000
Ready for inference
```

**Terminal 2: Test LLM Endpoint**

```bash
# Wait 30 seconds for container to fully start

# Test the endpoint
curl http://localhost:8000/v1/models

# Should return:
# {"object":"list","data":[{"id":"qwen2.5-1.5b-instruct","object":"model"}]}
```

### 3.5 Monitor LLM Performance

```bash
# Watch GPU memory (should be < 1.5GB for just LLM)
nvidia-smi -l 1

# Check container logs
docker logs <container-id>
```

**Acceptance Criteria:**
- ✅ Container running (`docker ps` shows tensorrt_llm)
- ✅ Endpoint responds to `/v1/models`
- ✅ GPU memory < 1.5GB
- ✅ No errors in logs

---

## Step 4: Joint Testing (VLM + LLM)

Once both containers are running, test them together:

### 4.1 Start Both Containers

**Terminal 1: VLM**
```bash
cd ~/edgechef
./infra/jetson/run-vlm.sh
```

**Terminal 2: LLM**
```bash
cd ~/edgechef
./infra/jetson/run-llm.sh
```

**Terminal 3: Monitor**
```bash
watch -n 1 nvidia-smi
```

### 4.2 Check Combined GPU Memory

```bash
nvidia-smi

# Should show:
# GPU Memory Usage: ~4-5GB (VLM ~2-3GB + LLM ~1.5-2GB)
# Temperature: <65°C
```

### 4.3 Test Full Pipeline

In Terminal 4, test the EdgeChef pipeline:

```bash
cd ~/edgechef
source .venv/bin/activate

# Test with real containers (not mock)
python src/cli.py \
  --vlm-url http://localhost:8899 \
  --llm-url http://localhost:8000 \
  --recipe pasta_marinara \
  --port 8080 &

# Wait 5 seconds, then test UI
sleep 5
curl http://localhost:8080/health

# Check pipeline state
curl http://localhost:8080/state
```

---

## Step 5: Automated Startup

### 5.1 Create Docker Compose (Optional)

Create `~/edgechef/docker-compose.yml`:

```yaml
version: '3.8'

services:
  vlm:
    image: dustynv/nano_llm:r36.2.0
    runtime: nvidia
    network_mode: host
    environment:
      CUDA_VISIBLE_DEVICES: '0'
    volumes:
      - ./models/vlm:/models
      - ./data:/data
    command: python3 -m nano_llm.chat --api --host 0.0.0.0 --port 8899 --model nanovlm

  llm:
    image: dustynv/tensorrt_llm:r36.2.0
    runtime: nvidia
    network_mode: host
    environment:
      CUDA_VISIBLE_DEVICES: '0'
      TRT_LLM_BATCH_SIZE: '1'
    volumes:
      - ./models/llm:/models
      - ./data:/data
    depends_on:
      - vlm
    command: python3 -m tensorrt_llm.tools.chat --model-path /models/qwen2.5-1.5b-instruct --api --host 0.0.0.0 --port 8000
```

### 5.2 Start All Containers

```bash
cd ~/edgechef

# Start both containers
docker-compose up -d

# Check status
docker-compose ps

# View logs
docker-compose logs -f vlm
docker-compose logs -f llm
```

### 5.3 Stop Containers

```bash
# Stop all
docker-compose down

# Or kill specific container
docker stop <container-id>
```

---

## Troubleshooting

### Container Won't Start

**Symptom:** `docker run` fails immediately

**Solutions:**
```bash
# Check NVIDIA runtime
docker info | grep -i runtime

# Verify image exists
docker images | grep dustynv

# Try without GPU first
docker run --rm dustynv/nano_llm:r36.2.0 python3 --version
```

### Endpoint Not Responding

**Symptom:** `curl` returns connection refused

**Solutions:**
```bash
# Wait longer (containers take 30-60 seconds to start)
sleep 60
curl http://localhost:8899/v1/models

# Check container is actually running
docker ps

# Check container logs
docker logs <container-id>

# Verify port is open
netstat -an | grep 8899
```

### Out of Memory (OOM)

**Symptom:** Container crashes with OOM error

**Solutions:**
```bash
# Check available memory
free -h
tegrastats | head -20

# Kill other processes
docker kill $(docker ps -q)

# Reduce batch size
# Edit run script: TRT_LLM_BATCH_SIZE=1
```

### GPU Memory Not Releasing

**Symptom:** GPU memory stays high after container stops

**Solutions:**
```bash
# Force GPU memory reset
sudo fuser -v /dev/nvidia* -k

# Or restart GPU driver
sudo systemctl restart nvargus-daemon
```

### Slow Inference

**Symptom:** Captions/guidance taking >3 seconds

**Solutions:**
```bash
# Check GPU temperature
nvidia-smi

# Verify no CPU throttling
tegrastats | grep "GR3D_FREQ"

# Check container CPU/memory stats
docker stats <container-id>

# Reduce capture rate
python src/cli.py --mock  # Test with mock first
```

---

## Performance Benchmarks

### VLM Container Expected Performance

```
Model: NanoVLM
Resolution: 1280x720
GPU Memory: 2.5-3.0 GB
Inference Latency: 600-900ms
FPS (at 0.5 fps capture): 1 caption per 2 seconds
Batch Size: 1
```

### LLM Container Expected Performance

```
Model: Qwen2.5-1.5B-Instruct INT4
GPU Memory: 1.2-1.5 GB
Inference Latency (100 tokens): 1.5-2.0 seconds
Context Length: 4096 tokens
Batch Size: 1
```

### Combined System

```
VLM + LLM Total GPU Memory: 4.0-4.5 GB
Thermal: 55-70°C under load
Power: ~20-25W
Throughput: 1 guidance per 4-5 seconds (depends on recipe context)
```

---

## Next Steps

Once both containers are running and tested:

1. ✅ Commit container setup to git (document commands)
2. ✅ Update `infra/jetson/README.md` with these steps
3. ✅ Start `mvp-wire-vlm` task (connect frame sampler to real VLM)
4. ✅ Start `mvp-caption-buffer` task (wire buffer to real LLM context)

---

## Files Created/Modified

After completing this guide, you should have:

- ✅ `infra/jetson/run-vlm.sh` — VLM container startup script
- ✅ `infra/jetson/run-llm.sh` — LLM container startup script
- ✅ `infra/jetson/README.md` — Updated with container setup
- ✅ `docker-compose.yml` — (Optional) Automated startup
- ✅ `docs/CONTAINER_SETUP.md` — This guide

---

**Ready to start? SSH to Jetson and begin with Step 1!**

```bash
ssh evi@10.45.48.53
cd ~/edgechef
# Follow steps 1-4 above
```
