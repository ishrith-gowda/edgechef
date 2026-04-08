# architecture

## system overview

edgechef is a dual-path real-time cooking assistant running on nvidia jetson orin nano.

## high-level architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              EDGECHEF SYSTEM                                 │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌──────────────┐                                                            │
│  │   WEBCAM     │                                                            │
│  │  (USB/CSI)   │                                                            │
│  └──────┬───────┘                                                            │
│         │                                                                    │
│         ▼                                                                    │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │                        FRAME SAMPLER                                  │   │
│  │                    (OpenCV VideoCapture)                              │   │
│  └─────────────────────────────┬────────────────────────────────────────┘   │
│                                │                                             │
│              ┌─────────────────┼─────────────────┐                          │
│              │                 │                 │                          │
│              ▼                 │                 ▼                          │
│  ┌───────────────────┐         │    ┌───────────────────┐                   │
│  │   FAST PATH       │         │    │   SLOW PATH       │                   │
│  │   (2 fps)         │         │    │   (0.5 fps)       │                   │
│  │                   │         │    │                   │                   │
│  │  ┌─────────────┐  │         │    │  ┌─────────────┐  │                   │
│  │  │ CV Detector │  │         │    │  │ VLM         │  │                   │
│  │  │ (TensorRT)  │  │         │    │  │ Captioner   │  │                   │
│  │  │ ~20-30ms    │  │         │    │  │ ~500-1000ms │  │                   │
│  │  └──────┬──────┘  │         │    │  └──────┬──────┘  │                   │
│  │         │         │         │    │         │         │                   │
│  │         ▼         │         │    │         ▼         │                   │
│  │  ┌─────────────┐  │         │    │  ┌─────────────┐  │                   │
│  │  │ Alert       │  │         │    │  │ Ring Buffer │  │                   │
│  │  │ Logic       │  │         │    │  │ (30 slots)  │  │                   │
│  │  │ <200ms e2e  │  │         │    │  └──────┬──────┘  │                   │
│  │  └──────┬──────┘  │         │    │         │         │                   │
│  └─────────┼─────────┘         │    │         ▼         │                   │
│            │                   │    │  ┌─────────────┐  │                   │
│            │                   │    │  │ LLM         │  │                   │
│            │                   │    │  │ Reasoner    │  │                   │
│            │                   │    │  │ ~1500-2000ms│  │                   │
│            │                   │    │  └──────┬──────┘  │                   │
│            │                   │    └─────────┼─────────┘                   │
│            │                   │              │                             │
│            │                   │              ▼                             │
│            │                   │    ┌─────────────────┐                     │
│            │                   │    │ TTS Engine      │                     │
│            │                   │    │ (piper/espeak)  │                     │
│            │                   │    └────────┬────────┘                     │
│            │                   │             │                              │
│            ▼                   ▼             ▼                              │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │                           OUTPUT LAYER                                │   │
│  │  ┌─────────────────────────────────────────────────────────────────┐ │   │
│  │  │                      WEB UI (Flask/FastAPI)                      │ │   │
│  │  │  • Guidance text display                                         │ │   │
│  │  │  • Alert overlay (red banner)                                    │ │   │
│  │  │  • Recipe progress                                               │ │   │
│  │  │  • Timer management                                              │ │   │
│  │  └─────────────────────────────────────────────────────────────────┘ │   │
│  │  ┌─────────────────────────────────────────────────────────────────┐ │   │
│  │  │                      AUDIO OUTPUT                                │ │   │
│  │  │  • TTS guidance narration                                        │ │   │
│  │  │  • Immediate alert sounds                                        │ │   │
│  │  └─────────────────────────────────────────────────────────────────┘ │   │
│  └──────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

## component details

### frame sampler
- captures frames from webcam using opencv
- maintains two sampling rates for different paths
- handles camera errors and reconnection

### vlm captioner
- uses `vikhyatk/moondream2` @ revision `2024-05-20` via `dustynv/transformers:r36.2.0`
- served as an openai-compatible flask server on port 8899 (`infra/scripts/vlm_server.py`)
- runs in fp16 on jetson gpu; uses `encode_image` + `answer_question` api
- produces one-sentence text descriptions

### ring buffer
- fixed-size circular buffer (30 slots)
- stores timestamped captions
- supports llm-driven compaction

### llm reasoner
- `qwen2.5:1.5b` served by ollama via `dustynv/ollama:r36.4.0` on port 11434
- openai-compatible `/v1/chat/completions` endpoint
- receives rolling context + current observation
- generates guidance text

### cv detector
- trained on edge impulse
- detects smoke, fire, boilover, empty heat
- runs at 30+ fps

### output layer
- web ui for visual feedback
- tts for audio guidance
- immediate alerts for safety

## memory budget

| component | model | estimated memory |
|-----------|-------|-----------------|
| vlm | moondream2 fp16 | ~4000 mb |
| llm | qwen2.5:1.5b (ollama) | ~1500 mb |
| cv | tensorrt detector | ~300 mb |
| system | os + python | ~500 mb |
| **total** | | **~6300 mb** |

note: jetson orin nano has 8gb unified memory shared between cpu and gpu. both model containers run concurrently.

## latency targets

| metric | target |
|--------|--------|
| vlm caption | <1000ms |
| llm response | <2000ms |
| cv detection | <30ms |
| e2e slow path | <5000ms |
| e2e fast path | <200ms |

## design decisions

see `docs/adr/` for architecture decision records.
