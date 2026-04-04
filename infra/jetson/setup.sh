#!/bin/bash
# jetson initial setup script
# run this on the jetson after cloning the repository

set -e

echo "=== edgechef jetson setup ==="

# colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # no color

# check we're on jetson
if ! command -v tegrastats &> /dev/null; then
    echo -e "${RED}error: this script should run on nvidia jetson${NC}"
    exit 1
fi

echo -e "${GREEN}✓ running on jetson${NC}"

# check jetpack
echo ""
echo "=== checking jetpack ==="
if [ -f /etc/nv_tegra_release ]; then
    cat /etc/nv_tegra_release
    echo -e "${GREEN}✓ jetpack found${NC}"
else
    echo -e "${RED}error: jetpack not found${NC}"
    exit 1
fi

# check cuda
echo ""
echo "=== checking cuda ==="
if command -v nvcc &> /dev/null; then
    nvcc --version
    echo -e "${GREEN}✓ cuda found${NC}"
else
    echo -e "${RED}error: cuda not found${NC}"
    exit 1
fi

# check docker
echo ""
echo "=== checking docker ==="
if command -v docker &> /dev/null; then
    docker --version
    echo -e "${GREEN}✓ docker found${NC}"
else
    echo -e "${YELLOW}warning: docker not found, installing...${NC}"
    sudo apt-get update
    sudo apt-get install -y docker.io
    sudo usermod -aG docker $USER
    echo -e "${YELLOW}please logout and login again for docker group${NC}"
fi

# check nvidia container toolkit
echo ""
echo "=== checking nvidia container toolkit ==="
if docker info 2>/dev/null | grep -q "nvidia"; then
    echo -e "${GREEN}✓ nvidia runtime found${NC}"
else
    echo -e "${YELLOW}warning: nvidia runtime not configured${NC}"
    echo "run: sudo nvidia-ctk runtime configure --runtime=docker"
fi

# create directories
echo ""
echo "=== creating directories ==="
mkdir -p models/vlm models/llm models/cv
mkdir -p data/test_images data/recordings
mkdir -p logs
echo -e "${GREEN}✓ directories created${NC}"

# create python environment
echo ""
echo "=== setting up python environment ==="
if [ ! -d ".venv" ]; then
    python3 -m venv .venv --system-site-packages
    echo -e "${GREEN}✓ virtual environment created${NC}"
else
    echo -e "${YELLOW}virtual environment already exists${NC}"
fi

source .venv/bin/activate

# install dependencies
echo ""
echo "=== installing dependencies ==="
pip install --upgrade pip
pip install -r requirements.txt
echo -e "${GREEN}✓ dependencies installed${NC}"

# check camera
echo ""
echo "=== checking camera ==="
if [ -e /dev/video0 ]; then
    echo -e "${GREEN}✓ camera found at /dev/video0${NC}"
else
    echo -e "${YELLOW}warning: no camera found at /dev/video0${NC}"
    echo "available video devices:"
    ls /dev/video* 2>/dev/null || echo "none found"
fi

# summary
echo ""
echo "=== setup complete ==="
echo ""
echo "next steps:"
echo "1. activate environment: source .venv/bin/activate"
echo "2. pull containers (see infra/jetson/README.md)"
echo "3. download models (see docs/architecture.md)"
echo "4. run tests: pytest tests/unit/ -v"
echo ""
echo -e "${GREEN}edgechef jetson setup complete!${NC}"
