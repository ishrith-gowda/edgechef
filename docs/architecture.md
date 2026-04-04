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
- uses nanovlm or llava-tiny from jetson ai lab
- produces one-sentence text descriptions
- optimized with tensorrt

### ring buffer
- fixed-size circular buffer (30 slots)
- stores timestamped captions
- supports llm-driven compaction

### llm reasoner
- llama 3.2 3b int4 via tensorrt-llm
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

| component | estimated memory |
|-----------|-----------------|
| vlm | ~2000 mb |
| llm | ~3500 mb |
| cv | ~300 mb |
| system | ~500 mb |
| buffer | ~700 mb |
| **total** | **~7000 mb** |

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
