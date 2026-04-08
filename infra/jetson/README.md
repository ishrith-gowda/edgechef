# jetson development setup

this document covers the development workflow for edgechef on nvidia jetson orin nano.

---

## development strategy: hybrid local + jetson

### why hybrid?

| task | where | reason |
|------|-------|--------|
| code editing | local or remote ssh | better ide experience |
| linting, formatting | local + ci | fast, no gpu needed |
| unit tests (non-gpu) | local + ci | fast iteration |
| gpu inference testing | jetson only | cuda/tensorrt required |
| integration tests | jetson only | full hardware stack |
| benchmarking | jetson only | accurate performance data |
| model optimization | jetson only | tensorrt compilation |

### workflow options

#### option 1: vs code remote ssh (recommended)

edit code directly on jetson via ssh, with full ide features.

```bash
# install remote ssh extension in vs code
# press ctrl+shift+p -> "Remote-SSH: Connect to Host"
# enter: evi@10.45.48.53
# password when prompted

# once connected, open the project folder
# all editing happens on jetson, all gpu features available
```

**pros**: seamless, full gpu access, no sync needed
**cons**: requires network connection to jetson

#### option 2: local edit + git sync

develop locally, push to github, pull on jetson.

```bash
# local machine
git add . && git commit -m "add: new feature" && git push

# on jetson (ssh)
cd ~/edgechef
git pull origin main
pytest tests/integration/ -v
```

**pros**: works offline, familiar git workflow
**cons**: sync friction, merge conflicts possible

#### option 3: rsync for rapid iteration

for fast iteration without git commits.

```bash
# from local machine (do NOT include sensitive files)
rsync -avz --exclude='.git' --exclude='__pycache__' --exclude='.venv' \
  ./src ./tests ./configs \
  evi@10.45.48.53:~/edgechef/
```

**pros**: fast, no git commits for wip
**cons**: overwrites, need to be careful

---

## jetson initial setup

### 1. clone repository

```bash
ssh evi@10.45.48.53
cd ~
git clone https://github.com/ishrith-gowda/edgechef.git
cd edgechef
```

### 2. verify jetpack and cuda

```bash
# check jetpack version
cat /etc/nv_tegra_release

# check cuda
nvcc --version

# check gpu
nvidia-smi  # or tegrastats for jetson
```

### 3. create python environment

```bash
# use system python with cuda bindings
python3 -m venv .venv --system-site-packages
source .venv/bin/activate

# install project dependencies
pip install -r requirements.txt

# verify opencv with cuda
python3 -c "import cv2; print(cv2.getBuildInformation())" | grep CUDA
```

### 4. pull containers

```bash
# vlm container (dustynv/transformers — hosts moondream2)
docker pull dustynv/transformers:r36.2.0

# llm container (Ollama — serves qwen2.5:1.5b)
docker pull dustynv/ollama:r36.4.0

# verify images
docker images | grep -E 'transformers|ollama'
```

### 5. pre-download model weights (one-time)

model weights are stored in host directories so containers start instantly.

```bash
# vlm weights — moondream2 @ 2024-05-20 (stored in HF cache format)
mkdir -p ~/data/models/huggingface
# run the VLM container once to pull weights, or use huggingface-cli:
docker run --rm \
  -v ~/data/models/huggingface:/data/models/huggingface \
  -e HF_HOME=/data/models/huggingface \
  dustynv/transformers:r36.2.0 \
  python3 -c "
from transformers import AutoModelForCausalLM, AutoTokenizer
AutoTokenizer.from_pretrained('vikhyatk/moondream2', revision='2024-05-20', trust_remote_code=True)
AutoModelForCausalLM.from_pretrained('vikhyatk/moondream2', revision='2024-05-20', trust_remote_code=True)
print('done')
"

# llm weights — qwen2.5:1.5b is pulled by start_llm.sh automatically
mkdir -p ~/data/models/ollama
```

### 6. start inference servers

```bash
# start the VLM server (moondream2 on port 8899)
bash infra/jetson/start_vlm.sh

# start the LLM server (Ollama / qwen2.5:1.5b on port 11434)
bash infra/jetson/start_llm.sh
```

### 7. quick inference sanity check

```bash
# check VLM
curl -sf http://localhost:8899/healthz && echo "VLM ok"

# check LLM
curl -sf http://localhost:11434/api/tags | python3 -c "import sys,json; d=json.load(sys.stdin); print('LLM ok, models:', [m['name'] for m in d.get('models',[])])"
```

### 6. verify camera

```bash
# list cameras
ls /dev/video*

# test capture
python3 -c "
import cv2
cap = cv2.VideoCapture(0)
ret, frame = cap.read()
print(f'Camera working: {ret}, Frame shape: {frame.shape if ret else None}')
cap.release()
"
```

---

## directory structure on jetson

```
~/edgechef/                    # project root
├── src/                       # source code (synced from git)
├── tests/                     # tests (synced from git)
├── configs/                   # configs (synced from git)
├── infra/                     # infrastructure scripts (synced from git)
│   ├── docker/                # Dockerfiles for VLM and LLM containers
│   ├── jetson/                # start_vlm.sh, start_llm.sh, this README
│   └── scripts/               # vlm_server.py, llm_server.py (run inside containers)
└── ~/data/                    # model cache + data (host, not in git)
    ├── models/
    │   ├── huggingface/       # moondream2 HF cache (mounted into VLM container)
    │   └── ollama/            # Ollama model store (mounted into LLM container)
    ├── test_images/           # test images
    └── recordings/            # session recordings
```

note: `~/data/` lives in the user's home directory and is not tracked by git.

---

## running tests

### unit tests (can run locally or on jetson)

```bash
pytest tests/unit/ -v
```

### integration tests (jetson only)

```bash
# activate environment
source .venv/bin/activate

# run integration tests
pytest tests/integration/ -v

# run with specific gpu tests
pytest tests/integration/test_vlm_pipeline.py -v
```

### benchmarks (jetson only)

```bash
# run benchmark suite
python3 -m notebooks.benchmarks.run_all

# or specific benchmark
python3 -m notebooks.benchmarks.vlm_latency
```

---

## ssh key setup (recommended)

avoid typing password repeatedly:

```bash
# on your local machine
ssh-keygen -t ed25519 -C "your_email@berkeley.edu"
ssh-copy-id evi@10.45.48.53

# now you can ssh without password
ssh evi@10.45.48.53
```

---

## troubleshooting

### camera not found

```bash
# check device permissions
ls -la /dev/video*
sudo usermod -a -G video $USER
# logout and login again
```

### cuda out of memory

```bash
# check gpu memory
tegrastats

# kill other gpu processes
sudo fuser -v /dev/nvidia*
```

### container won't start

```bash
# check docker runtime
docker info | grep -i runtime

# ensure nvidia runtime is default
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

---

## ci/cd with jetson

github actions run lint/test on ubuntu (no gpu).
jetson-specific tests must be run manually or via self-hosted runner.

### option: self-hosted runner on jetson

```bash
# download runner
mkdir actions-runner && cd actions-runner
curl -o actions-runner-linux-arm64-2.x.x.tar.gz -L <url>
tar xzf actions-runner-linux-arm64-2.x.x.tar.gz

# configure
./config.sh --url https://github.com/ishrith-gowda/edgechef --token <token>

# run as service
sudo ./svc.sh install
sudo ./svc.sh start
```

then tag jetson-specific jobs with `runs-on: self-hosted`.

---

## environment variables on jetson

create `~/.edgechef.env`:

```bash
export EDGECHEF_MODEL_PATH=~/edgechef/models
export EDGECHEF_LOG_LEVEL=DEBUG
export EDGECHEF_CAMERA_DEVICE=0
```

add to `~/.bashrc`:

```bash
source ~/.edgechef.env
```
