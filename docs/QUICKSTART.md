# EdgeChef Quickstart

Get EdgeChef running in 60 seconds.

## Setup (One-Time)

```bash
# Clone and setup
git clone https://github.com/ishrith-gowda/edgechef.git
cd edgechef

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Running with Mock VLM/LLM (No Containers)

Perfect for testing without real models:

```bash
python src/cli.py --mock
```

Open browser: `http://localhost:8000`

**Variations:**

```bash
# With specific recipe
python src/cli.py --mock --recipe pasta_marinara

# Different port
python src/cli.py --mock --port 8080

# Without audio
python src/cli.py --mock --no-audio
```

## Running with Real VLM/LLM Containers

Requires Docker containers running on your system or Jetson.

**Verify containers are accessible:**

```bash
# Check VLM (should return 200)
curl http://localhost:8899/v1/models

# Check LLM (should return 200)
curl http://localhost:8000/v1/models
```

**Run the app:**

```bash
# Default: VLM on 8899, LLM on 8000
python src/cli.py
```

**Custom URLs:**

```bash
python src/cli.py --vlm-url http://localhost:8899 --llm-url http://localhost:8000
```

**Remote Jetson:**

```bash
python src/cli.py --vlm-url http://10.45.48.53:8899 --llm-url http://10.45.48.53:8000
```

**Full example:**

```bash
python src/cli.py \
  --vlm-url http://localhost:8899 \
  --llm-url http://localhost:8000 \
  --recipe pasta_marinara \
  --port 8080 \
  --no-audio
```

Open browser: `http://localhost:8080`

## All Options

```bash
python src/cli.py --help
```

| Flag | Description | Default |
|------|-------------|---------|
| `--mock` | Use mock VLM/LLM (no containers) | real models |
| `--vlm-url` | VLM container URL | `http://localhost:8899` |
| `--llm-url` | LLM container URL | `http://localhost:8000` |
| `--recipe` | Recipe ID to load | none |
| `--camera` | Camera device index | `0` |
| `--port` | Web server port | `8000` |
| `--host` | Web server host | `0.0.0.0` |
| `--no-audio` | Disable TTS audio | enabled |
| `--settings` | Settings YAML path | `configs/settings.yaml` |

## What Happens

**With `--mock`:**
- Frame sampler captures from webcam
- Mock VLM returns: `"Pot on stove with boiling water"`
- Mock LLM returns: `"Add pasta to boiling water..."`
- Web UI displays pipeline state in real-time

**With real containers:**
- Frame sampler captures from webcam
- Real VLM generates actual visual captions
- Real LLM generates contextual cooking guidance
- Web UI displays captions + guidance + alerts
- Optional: TTS speaks guidance aloud

## Stop the App

Press `Ctrl+C` to gracefully shutdown.

## Troubleshooting

**Camera not found:**
```bash
# Check if camera is accessible
python -c "
import cv2
cap = cv2.VideoCapture(0)
print('✓ Camera OK' if cap.isOpened() else '✗ Camera not found')
cap.release()
"
```

**Container connection failed:**
```bash
# Verify VLM is running
docker ps | grep vlm

# Test VLM endpoint
curl -v http://localhost:8899/v1/models
```

**Port already in use:**
```bash
# Use a different port
python src/cli.py --mock --port 8888
```

---

## Wiring VLM/LLM (mvp-wire-vlm and mvp-caption-buffer)

### What is "Wiring"?

Replacing mock components with real container calls. The infrastructure is already built—you just plug in the containers.

### Data Flow

**With Mock (Current):**
```
Camera → Frame Sampler → MockCaptioner ("Pot on stove") → Caption Buffer → MockLLM ("Add salt") → UI
```

**After Wiring (Real):**
```
Camera → Frame Sampler → VLMCaptioner (HTTP to 8899) → Caption Buffer → LLMReasoner (HTTP to 8000) → UI
```

### Code Already Exists

The CLI already supports both modes:

```bash
# Current (mock)
python src/cli.py --mock

# After wiring (real containers)
python src/cli.py \
  --vlm-url http://localhost:8899 \
  --llm-url http://localhost:8000
```

Same command, different classes:
- `MockCaptioner` → `VLMCaptioner`
- `MockLLMReasoner` → `LLMReasoner`

Both implement the same interface, so the pipeline doesn't care which one you use.

### What You Need to Do

1. **Now (no containers):**
   - Improve caption buffer tests
   - Verify prompt builder reads from buffer
   - Run E2E tests with mock data

2. **After containers ready:**
   - Verify VLM container produces real captions
   - Verify caption buffer receives them
   - Verify LLM receives buffer context
   - Run integration tests

### Key Files

- `src/edgechef/models/vlm_captioner.py` — Both MockCaptioner and VLMCaptioner (already implemented)
- `src/edgechef/models/llm_reasoner.py` — Both MockLLMReasoner and LLMReasoner (already implemented)
- `src/edgechef/pipeline/cooking_pipeline.py` — Pipeline that uses them (already wired)
- `src/edgechef/pipeline/caption_buffer.py` — Buffer (already works with mock or real)
- `src/edgechef/pipeline/prompt_builder.py` — Builds LLM prompts from buffer (verify flow)

### Testing

```bash
# With mock (test now)
pytest tests/test_caption_buffer.py -v
python src/cli.py --mock --recipe pasta_marinara

# With real containers (after pulling)
pytest tests/test_integration.py -v
python src/cli.py --vlm-url http://localhost:8899 --llm-url http://localhost:8000
```

---

For more details, see [RUNNING.md](RUNNING.md), [CONTAINER_SETUP.md](CONTAINER_SETUP.md), and [../PHASE2_KICKOFF.md](../PHASE2_KICKOFF.md)
