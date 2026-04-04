# EdgeChef Task Assignment Matrix

**Version:** 3.0 — Ishrith/Vincent Task Swap + NVIDIA SDK Integration  
**Last Updated:** 2026-04-04  
**Status:** Active — Living Document  

---

## Table of Contents

1. [Purpose and Overview](#1-purpose-and-overview)
2. [Team Roster and Roles](#2-team-roster-and-roles)
3. [File Ownership Map](#3-file-ownership-map)
4. [Merge Conflict Prevention Strategy](#4-merge-conflict-prevention-strategy)
5. [Phase 1: Jetson Bringup and Foundation](#5-phase-1-jetson-bringup-and-foundation)
6. [Phase 2: MVP Integration and UI](#6-phase-2-mvp-integration-and-ui)
7. [Phase 3: CV Safety System](#7-phase-3-cv-safety-system)
8. [Phase 4: Polish and Stretch Goals](#8-phase-4-polish-and-stretch-goals)
9. [Dependency Graph](#9-dependency-graph)
10. [Merge Order Protocol](#10-merge-order-protocol)
11. [Code Review Assignments](#11-code-review-assignments)
12. [Testing Requirements by Task](#12-testing-requirements-by-task)
13. [Documentation Requirements by Task](#13-documentation-requirements-by-task)
14. [Integration Points and Handoffs](#14-integration-points-and-handoffs)
15. [Communication Protocol](#15-communication-protocol)
16. [Risk Mitigation](#16-risk-mitigation)
17. [Progress Tracking](#17-progress-tracking)
18. [Appendix A: Task Detail Cards](#appendix-a-task-detail-cards)
19. [Appendix B: File Path Reference](#appendix-b-file-path-reference)
20. [Appendix C: Git Commands Quick Reference](#appendix-c-git-commands-quick-reference)

---

## 1. Purpose and Overview

### 1.1 Document Purpose

This document serves as the **single source of truth** for all task assignments, file ownership, and coordination protocols for the EdgeChef project. Every developer must read this document completely before starting any work.

### 1.2 Core Objectives

1. **Prevent merge conflicts** by assigning exclusive file ownership to each developer
2. **Enable parallel development** by ensuring tasks have no code-level dependencies within a phase
3. **Ensure quality** by defining explicit acceptance criteria for every task
4. **Maintain velocity** by providing clear handoff protocols between phases
5. **Document decisions** by tracking technical choices and their rationale

### 1.3 How to Use This Document

1. **Before starting work:** Check your assigned tasks for the current phase
2. **Before creating a branch:** Verify you own all files you plan to modify
3. **Before opening a PR:** Review the acceptance criteria and testing requirements
4. **Before merging:** Confirm all dependencies are satisfied and reviewers have approved
5. **After merging:** Update the progress tracking section

### 1.4 Document Conventions

- Task IDs use kebab-case (e.g., `mvp-frame-sampler`)
- File paths are relative to repository root
- Phases must be completed in order; tasks within a phase can be parallel
- 🔴 = Blocked, 🟡 = In Progress, 🟢 = Complete, ⚪ = Not Started

---

## 2. Team Roster and Roles

### 2.1 Team Members

| Name | GitHub Username | Email | Primary Role | Secondary Role |
|------|-----------------|-------|--------------|----------------|
| Ishrith Gowda | ishrith-gowda | — | Project Lead, Systems | Integration |
| Vincent Tran | Resetz | vincent.samuel.tran07@gmail.com | ML/CV, Backend | Testing |
| Ella Mosquera | ellamosquera2007 | ellamosquera2007@berkeley.edu | ML/LLM, Containers | Documentation |

### 2.2 Role Definitions

**Project Lead (Ishrith)**
- Final decision authority on technical disputes
- Responsible for Jetson hardware setup and maintenance
- Owns LLM prompt engineering and integration (Phase 2+)
- Owns web UI and TTS integration (Phase 2+)
- Manages merge order and conflict resolution
- Conducts final review before phase completion

**Systems/Pipeline Specialist (Vincent)**
- Owns frame capture and computer vision pipeline
- Owns system integration and pipeline orchestration (Phase 2+)
- Responsible for CV model training and optimization
- Responsible for DeepStream/TensorRT integration
- Writes integration tests for pipeline modules

**ML/LLM Specialist (Ella)**
- Owns VLM and LLM container setup and configuration
- Responsible for model loading and inference optimization
- Owns TensorRT-LLM and ONNX Runtime integration
- Owns multi-camera integration (stretch goal)
- Writes benchmarks and performance documentation

### 2.3 Availability and Time Zones

All team members should communicate availability in the team chat. Assume:
- Core hours: 10:00 AM - 6:00 PM PT
- Response time for code reviews: < 4 hours during core hours
- Blocking issues: Escalate immediately via team chat

### 2.4 NVIDIA SDK Stack and Ownership

EdgeChef utilizes NVIDIA's edge computing stack. Each SDK component has an assigned owner:

| SDK Component | Purpose | Owner | Priority |
|---------------|---------|-------|----------|
| **DeepStream SDK** | Camera stream orchestration, multi-camera pipeline | Vincent | P1 — Phase 2 |
| **TensorRT** | CV/object detection inference engine, optimized for real-time | Vincent | P0 — Phase 2 |
| **TensorRT-LLM** | LLM/VLM inference engine, optimized for language + multimodal | Ella | P0 — Phase 2 |
| **ONNX Runtime** | Alternative inference path, hardware-agnostic for benchmarking | Ella | P2 — Phase 3 |
| **Jetson Zoo** | Baseline dependencies, pre-built containers for Jetson | Ishrith | P0 — Phase 1 |
| **Edge Impulse** | Custom model training for hazard detection, browser-based | Vincent | P1 — Phase 2 |

#### SDK Integration Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                        EdgeChef Pipeline                          │
├──────────────────────────────────────────────────────────────────┤
│                                                                   │
│  ┌─────────────────┐    ┌─────────────────┐    ┌───────────────┐ │
│  │  DeepStream SDK │───▶│    TensorRT     │───▶│   CV Output   │ │
│  │  (Multi-Camera) │    │ (Hazard Detect) │    │   (Alerts)    │ │
│  │    [Vincent]    │    │    [Vincent]    │    │               │ │
│  └─────────────────┘    └─────────────────┘    └───────────────┘ │
│           │                                                       │
│           ▼                                                       │
│  ┌─────────────────┐    ┌─────────────────┐    ┌───────────────┐ │
│  │  Frame Sampler  │───▶│  TensorRT-LLM   │───▶│  LLM Output   │ │
│  │    (Capture)    │    │   (VLM + LLM)   │    │  (Guidance)   │ │
│  │    [Vincent]    │    │     [Ella]      │    │               │ │
│  └─────────────────┘    └─────────────────┘    └───────────────┘ │
│                                                                   │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │                     Jetson Zoo Containers                    │ │
│  │                        [Ishrith]                             │ │
│  │   NanoVLM | Qwen2.5-1.5B | piper-tts | OpenCV | FFmpeg       │ │
│  └─────────────────────────────────────────────────────────────┘ │
│                                                                   │
│  ┌─────────────────┐    ┌─────────────────┐                      │
│  │   Edge Impulse  │    │  ONNX Runtime   │                      │
│  │ (Model Training)│    │  (Benchmarking) │                      │
│  │    [Vincent]    │    │     [Ella]      │                      │
│  └─────────────────┘    └─────────────────┘                      │
│                                                                   │
└──────────────────────────────────────────────────────────────────┘
```

#### SDK Files and Directories

| SDK | Files | Owner |
|-----|-------|-------|
| DeepStream SDK | `infra/deepstream/`, `src/edgechef/capture/deepstream_pipeline.py` | Vincent |
| TensorRT | `src/edgechef/safety/tensorrt_detector.py`, `models/*.engine` | Vincent |
| TensorRT-LLM | `src/edgechef/models/tensorrt_llm.py`, `infra/containers/tensorrt-llm/` | Ella |
| ONNX Runtime | `src/edgechef/models/onnx_inference.py`, `models/*.onnx` | Ella |
| Jetson Zoo | `infra/jetson/`, `infra/containers/` | Ishrith |
| Edge Impulse | `data/edge_impulse/`, `scripts/export_edge_impulse.py` | Vincent |

---

## 3. File Ownership Map

### 3.1 Exclusive Ownership Principle

Each source file has exactly ONE owner. Only the owner may modify that file. This eliminates merge conflicts entirely.

**Exception:** Shared interface files (e.g., `__init__.py`, type definitions) may be modified by anyone but require approval from all affected parties.

### 3.2 Source Code Ownership

**Note:** File ownership was swapped between Ishrith and Vincent starting from Phase 2 based on team decision.

#### Ishrith (ishrith-gowda)

```
# Phase 2+ Ownership (swapped from Vincent)
src/edgechef/ui/
├── __init__.py                 # Ishrith — UI module (Phase 2+)
├── app.py                      # Ishrith — Flask/FastAPI app
├── routes.py                   # Ishrith — API routes
├── server.py                   # Ishrith — SSE server
├── prompt_builder.py           # Ishrith — LLM prompt construction
├── templates/                  # Ishrith — all HTML templates
│   ├── base.html
│   ├── index.html
│   ├── alerts.html
│   └── recipe.html
└── static/                     # Ishrith — all CSS/JS
    ├── css/
    │   └── style.css
    └── js/
        └── main.js

src/edgechef/audio/
├── __init__.py                 # Ishrith — TTS module (Phase 2+)
├── tts.py                      # Ishrith — text-to-speech
├── audio_player.py             # Ishrith — audio output
└── alert_sounds.py             # Ishrith — hazard audio alerts

configs/prompts/
├── system_prompt.txt           # Ishrith — LLM system prompt
└── user_prompt_template.txt    # Ishrith — user prompt template

# Original Ownership (maintained)
src/edgechef/utils/
├── __init__.py                 # Ishrith
├── config.py                   # Ishrith — configuration loading
├── logging.py                  # Ishrith — logging setup
└── timing.py                   # Ishrith — performance timing

configs/
├── settings.yaml               # Ishrith
└── logging.yaml                # Ishrith

tests/unit/
├── test_prompt_builder.py      # Ishrith
├── test_ui.py                  # Ishrith
└── test_audio.py               # Ishrith
```

#### Vincent (Resetz)

```
# Phase 2+ Ownership (swapped from Ishrith)
src/edgechef/pipeline/
├── __init__.py                 # Vincent — pipeline coordination (Phase 2+)
├── orchestrator.py             # Vincent — main pipeline coordination
├── cooking_pipeline.py         # Vincent — cooking pipeline implementation
├── caption_buffer.py           # Vincent — ring buffer implementation
├── frame_router.py             # Vincent — routes frames to VLM/CV
└── integration.py              # Vincent — system integration

# Original Ownership (maintained) + Jetson Infrastructure
infra/
├── jetson/                     # Vincent — all Jetson setup (VINCENT HAS JETSON ACCESS)
│   ├── README.md
│   ├── setup.sh
│   ├── flash-guide.md
│   ├── troubleshooting.md
│   └── deepstream-setup.md
├── scripts/
│   ├── deploy.sh               # Vincent — Jetson deployment
│   ├── sync-to-jetson.sh       # Vincent — sync to Jetson
│   └── install-deepstream.sh   # Vincent — DeepStream install
└── containers/
    └── docker-compose.yml      # Vincent (coordinates with Ella)

src/edgechef/capture/
├── __init__.py                 # Vincent
├── frame_sampler.py            # Vincent — OpenCV capture logic
├── frame_preprocessor.py       # Vincent — image preprocessing
├── deepstream_pipeline.py      # Vincent — DeepStream integration
└── camera_config.py            # Vincent — camera settings

src/edgechef/safety/
├── __init__.py                 # Vincent
├── detector.py                 # Vincent — CV hazard detector
├── tensorrt_detector.py        # Vincent — TensorRT inference
├── alert_manager.py            # Vincent — alert routing
└── hazard_types.py             # Vincent — hazard definitions

data/
├── hazard_images/              # Vincent — CV training data
│   ├── smoke/
│   ├── flame/
│   ├── boilover/
│   └── empty_pan/
├── edge_impulse/               # Vincent — Edge Impulse project
├── training/                   # Vincent — model exports
└── README.md                   # Vincent — data documentation

infra/deepstream/
├── README.md                   # Vincent — DeepStream setup
├── config/                     # Vincent — DeepStream configs
└── pipelines/                  # Vincent — DeepStream pipelines

tests/unit/
├── test_capture.py             # Vincent
├── test_safety.py              # Vincent
├── test_caption_buffer.py      # Vincent
└── test_pipeline.py            # Vincent

tests/integration/
├── test_frame_to_caption.py    # Vincent
├── test_vlm_pipeline.py        # Vincent
└── test_cv_pipeline.py         # Vincent
```

#### Ella (ellamosquera2007)

```
src/edgechef/models/
├── __init__.py                 # Ella
├── vlm_wrapper.py              # Ella — VLM inference wrapper
├── llm_wrapper.py              # Ella — LLM inference wrapper
├── model_config.py             # Ella — model configurations
└── quantization.py             # Ella — quantization utilities

src/edgechef/models/multi_camera/
├── __init__.py                 # Ella
├── stream_manager.py           # Ella — DeepStream integration
├── caption_merger.py           # Ella — multi-cam caption fusion
└── batch_inference.py          # Ella — batched inference

infra/containers/
├── vlm/                        # Ella
│   ├── Dockerfile
│   └── README.md
├── llm/                        # Ella
│   ├── Dockerfile
│   └── README.md
├── tensorrt-llm/               # Ella — TensorRT-LLM containers
│   ├── Dockerfile
│   └── README.md
└── deepstream/                 # Vincent — DeepStream containers
    ├── Dockerfile
    └── README.md

# TensorRT-LLM Integration
src/edgechef/models/tensorrt_llm.py    # Ella — TensorRT-LLM wrapper
src/edgechef/models/onnx_inference.py  # Ella — ONNX Runtime wrapper

configs/
├── prompts/                    # Ishrith — all prompt templates (swapped)
│   ├── system_prompt.txt
│   ├── caption_prompt.txt
│   └── summary_prompt.txt
├── recipes/                    # Ella — recipe definitions
│   ├── scrambled_eggs.yaml
│   ├── pasta.yaml
│   └── README.md
└── models/                     # Ella — model configs
    ├── vlm_config.yaml
    ├── llm_config.yaml
    ├── tensorrt_config.yaml    # Ella — TensorRT-LLM config
    ├── onnx_config.yaml        # Ella — ONNX Runtime config
    └── README.md

notebooks/
├── experiments/                # Ella
│   ├── vlm_benchmark.ipynb
│   ├── llm_latency.ipynb
│   ├── tensorrt_optimization.ipynb  # Ella — TensorRT-LLM experiments
│   └── memory_profiling.ipynb
├── benchmarks/                 # Ella
└── analysis/                   # Ella

docs/
├── architecture.md             # Ella (with Ishrith review)
├── model-selection.md          # Ella
├── nvidia-sdk-integration.md   # Ella — SDK documentation
├── benchmarks/                 # Ella
│   ├── vlm_benchmarks.md
│   ├── llm_benchmarks.md
│   └── tensorrt_benchmarks.md
└── research-log.md             # Ella

tests/unit/
├── test_models.py              # Ella
├── test_vlm.py                 # Ella
├── test_llm.py                 # Ella
├── test_tensorrt_llm.py        # Ella
└── test_onnx.py                # Ella

tests/integration/
├── test_vlm_inference.py       # Ella
├── test_llm_inference.py       # Ella
└── test_multi_camera.py        # Ella
```

### 3.3 Shared Files

These files may be modified by anyone but require explicit coordination:

```
src/edgechef/__init__.py        # Shared — coordinate before modifying
tests/conftest.py               # Shared — add fixtures, don't remove
requirements.txt                # Shared — add dependencies, coordinate
requirements-dev.txt            # Shared — add dependencies, coordinate
pyproject.toml                  # Ishrith only (project config)
README.md                       # Ishrith only (project overview)
PRD.md                          # Ishrith only (requirements)
instructions.md                 # Ishrith only (workflow)
TASK_ASSIGNMENTS.md             # Ishrith only (this file)
```

### 3.4 Adding New Files

When creating new files:
1. Place them in your owned directory
2. If the file needs to be in a shared location, coordinate with the owner
3. Document the new file in this ownership map via PR

---

## 4. Merge Conflict Prevention Strategy

### 4.1 Golden Rules

1. **Never modify files you don't own** — if you need a change, open an issue and assign the owner
2. **Never work on the same task** — each task has exactly one assignee
3. **Always pull before branching** — ensure you have the latest `main`
4. **Always rebase before opening PR** — `git pull --rebase origin main`
5. **Never force push to shared branches** — only force push to your own feature branches

### 4.2 Branch Naming Convention

```
<type>/<task-id>-<short-description>

Types:
- feat/     — new feature
- fix/      — bug fix
- docs/     — documentation
- test/     — tests only
- infra/    — infrastructure/config

Examples:
- feat/mvp-frame-sampler-opencv-capture
- feat/mvp-vlm-container-setup
- docs/mvp-flash-jetpack-guide
- test/mvp-caption-buffer-unit-tests
```

### 4.3 Conflict Resolution Process

If a conflict occurs despite following these rules:

1. **Stop** — do not attempt to resolve without coordination
2. **Notify** — message the team chat immediately
3. **Identify** — determine which commits caused the conflict
4. **Coordinate** — the file owner makes the final decision
5. **Resolve** — owner resolves the conflict in their branch
6. **Verify** — run full test suite after resolution

---

## 5. Phase 1: Jetson Bringup and Foundation

### 5.1 Phase Overview

**Goal:** Establish the hardware foundation and verify all containers run on Jetson.

**Duration:** 2-4 hours  
**Blockers:** Jetson must be physically accessible and connected to network  
**Success Criteria:** All three devs can SSH to Jetson and run inference tests

### 5.2 Vincent's Tasks (Phase 1)

**Note:** Vincent has Jetson access and handles all hardware setup.

#### Task: mvp-flash-jetpack

| Field | Value |
|-------|-------|
| **ID** | mvp-flash-jetpack |
| **Title** | Flash JetPack 6.x and Verify Hardware |
| **Assignee** | Vincent |
| **Priority** | P0 — Critical Path |
| **Dependencies** | None (starting task) |
| **Blocks** | mvp-vlm-container, mvp-llm-container, mvp-frame-sampler |
| **Estimated Time** | 1-2 hours |

**Description:**
Flash JetPack 6.x onto the Jetson Orin Nano. Verify CUDA, camera, and network connectivity. Document the process and any issues encountered.

**Acceptance Criteria:**
- [ ] JetPack 6.x successfully installed
- [ ] CUDA verified: `nvcc --version` returns 12.x
- [ ] Camera verified: `v4l2-ctl --list-devices` shows USB camera
- [ ] Network verified: SSH accessible from all team members' machines
- [ ] Python 3.10+ available
- [ ] Documentation updated in `infra/jetson/README.md`

**Files to Create/Modify:**
```
infra/jetson/README.md          # Setup documentation
infra/jetson/setup.sh           # Automated setup script
infra/jetson/flash-guide.md     # Step-by-step flash guide
infra/jetson/troubleshooting.md # Common issues and fixes
```

**Technical Specifications:**
- JetPack version: 6.0 or 6.1 (prefer latest stable)
- Storage: Minimum 64GB free after flash
- Network: Static IP or DHCP reservation recommended
- User account: `evi` (password: `12345678` — change in production)

**Verification Commands:**
```bash
# Verify CUDA
nvcc --version
nvidia-smi

# Verify camera
v4l2-ctl --list-devices
gst-launch-1.0 v4l2src device=/dev/video0 ! videoconvert ! autovideosink

# Verify Python
python3 --version
pip3 --version

# Verify network
hostname -I
curl -s ifconfig.me
```

**Rollback Plan:**
If flash fails, re-flash using NVIDIA SDK Manager from a Ubuntu host machine. Keep backup of any existing data.

---

#### Task: multi-deepstream (Stretch — Phase 1 if time permits)

| Field | Value |
|-------|-------|
| **ID** | multi-deepstream |
| **Title** | Install DeepStream SDK |
| **Assignee** | Vincent |
| **Priority** | P2 — Stretch Goal |
| **Dependencies** | mvp-flash-jetpack |
| **Blocks** | multi-add-cams |
| **Estimated Time** | 1-2 hours |

**Description:**
Install DeepStream SDK and verify single-camera pipeline matches OpenCV baseline. This is a stretch goal for Phase 1; can be deferred to Phase 2 if time is tight.

**Acceptance Criteria:**
- [ ] DeepStream 6.x installed
- [ ] Single-camera pipeline runs without errors
- [ ] Frame rate matches or exceeds OpenCV baseline
- [ ] Documentation in `infra/jetson/deepstream-setup.md`

**Files to Create/Modify:**
```
infra/jetson/deepstream-setup.md
infra/scripts/install-deepstream.sh
```

---

### 5.3 Ishrith's Tasks (Phase 1)

**Note:** Ishrith handles documentation and planning while Vincent sets up hardware.

#### Task: No Phase 1 tasks

Ishrith does not have Jetson access. Focus on:
- Reviewing PRD.md and TASK_ASSIGNMENTS.md
- Preparing Phase 2 UI/prompt work
- Coordinating team communication

---

### 5.4 Vincent's Tasks (Phase 1 continued)

#### Task: mvp-frame-sampler

| Field | Value |
|-------|-------|
| **ID** | mvp-frame-sampler |
| **Title** | Build Frame Sampler Module |
| **Assignee** | Vincent |
| **Priority** | P0 — Critical Path |
| **Dependencies** | mvp-flash-jetpack |
| **Blocks** | mvp-wire-vlm |
| **Estimated Time** | 1-2 hours |

**Description:**
Implement a frame sampler that captures frames from USB webcam at configurable FPS (default 0.5 fps for slow path, 2 fps for fast path). Frames should be saved to disk with timestamps for debugging.

**Acceptance Criteria:**
- [ ] Captures frames from `/dev/video0` at configurable FPS
- [ ] Frames saved to disk with ISO timestamp filenames
- [ ] Configurable resolution (default 640x480)
- [ ] Graceful handling of camera disconnection
- [ ] Unit tests with mock camera
- [ ] Passes `ruff check` and `mypy`

**Files to Create/Modify:**
```
src/edgechef/capture/__init__.py
src/edgechef/capture/frame_sampler.py
src/edgechef/capture/camera_config.py
tests/unit/test_capture.py
```

**Technical Specifications:**
```python
# frame_sampler.py interface

class FrameSampler:
    """Captures frames from webcam at specified interval."""
    
    def __init__(
        self,
        device: str = "/dev/video0",
        fps: float = 0.5,
        resolution: tuple[int, int] = (640, 480),
        output_dir: Path | None = None,
    ) -> None:
        """Initialize frame sampler.
        
        Args:
            device: Camera device path
            fps: Frames per second to capture
            resolution: (width, height) tuple
            output_dir: Directory to save frames (None = don't save)
        """
        ...
    
    def start(self) -> None:
        """Start capturing frames in background thread."""
        ...
    
    def stop(self) -> None:
        """Stop capturing and release camera."""
        ...
    
    def get_latest_frame(self) -> tuple[np.ndarray, datetime] | None:
        """Get most recent frame and timestamp."""
        ...
    
    def get_frame_queue(self) -> queue.Queue:
        """Get queue for consuming frames."""
        ...
```

**Unit Test Requirements:**
```python
# tests/unit/test_capture.py

def test_frame_sampler_initialization():
    """Test sampler initializes with default config."""
    ...

def test_frame_sampler_captures_at_correct_fps():
    """Test frame rate is within 10% of target."""
    ...

def test_frame_sampler_handles_camera_disconnect():
    """Test graceful handling when camera disconnects."""
    ...

def test_frame_sampler_saves_frames_to_disk():
    """Test frames are saved with correct timestamps."""
    ...

def test_frame_sampler_configurable_resolution():
    """Test resolution is applied correctly."""
    ...
```

**Dependencies to Add:**
```
# requirements.txt
opencv-python-headless>=4.8.0
numpy>=1.24.0
```

---

#### Task: cv-collect-data

| Field | Value |
|-------|-------|
| **ID** | cv-collect-data |
| **Title** | Collect CV Training Data |
| **Assignee** | Vincent |
| **Priority** | P1 — High |
| **Dependencies** | None |
| **Blocks** | cv-train-detector |
| **Estimated Time** | 2-3 hours |

**Description:**
Collect or source images for training the hazard detector. Categories: smoke, flame, boilover, empty pan on heat. Organize with clear directory structure and document all sources.

**Acceptance Criteria:**
- [ ] Minimum 100 images per category
- [ ] Images are diverse (different kitchens, lighting, angles)
- [ ] Clear directory structure in `data/hazard_images/`
- [ ] `data/README.md` documents all sources and licensing
- [ ] Negative examples (normal cooking) included
- [ ] Images resized to consistent dimensions

**Files to Create/Modify:**
```
data/
├── hazard_images/
│   ├── smoke/              # 100+ images
│   ├── flame/              # 100+ images
│   ├── boilover/           # 100+ images
│   ├── empty_pan/          # 100+ images
│   └── normal/             # 200+ negative examples
├── README.md               # Source documentation
└── LICENSE_IMAGES.md       # Image licensing info
```

**Data Sources (Suggested):**
- Kaggle fire/smoke datasets (check license)
- Roboflow public datasets
- YouTube frame extraction (fair use for research)
- Self-captured images
- Synthetic data generation

**Directory Structure:**
```
data/hazard_images/smoke/
├── smoke_001.jpg
├── smoke_002.jpg
├── ...
└── metadata.json           # Source, license, date for each image
```

---

#### Task: cv-train-detector

| Field | Value |
|-------|-------|
| **ID** | cv-train-detector |
| **Title** | Train CV Hazard Detector |
| **Assignee** | Vincent |
| **Priority** | P1 — High |
| **Dependencies** | cv-collect-data |
| **Blocks** | cv-integrate-detector |
| **Estimated Time** | 2-4 hours |

**Description:**
Train a lightweight classifier in Edge Impulse for hazard detection. Export as TensorRT engine for Jetson deployment. Target < 30ms inference time.

**Acceptance Criteria:**
- [ ] Model trained on collected data
- [ ] Accuracy > 90% on validation set
- [ ] Exported as TensorRT engine
- [ ] Inference time < 30ms on Jetson
- [ ] Training process documented
- [ ] Model versioned in `models/` directory

**Files to Create/Modify:**
```
data/training/
├── edge_impulse_project.json   # Project export
├── training_log.md             # Training notes
└── model_v1.engine             # TensorRT engine

docs/cv-training.md             # Training documentation
```

**Technical Specifications:**
- Input resolution: 96x96 or 224x224 (benchmark both)
- Architecture: MobileNetV2 or EfficientNet-Lite
- Quantization: INT8 for TensorRT
- Classes: smoke, flame, boilover, empty_pan, normal

---

### 5.4 Ella's Tasks (Phase 1)

#### Task: mvp-vlm-container

| Field | Value |
|-------|-------|
| **ID** | mvp-vlm-container |
| **Title** | Setup VLM Container |
| **Assignee** | Ella |
| **Priority** | P0 — Critical Path |
| **Dependencies** | mvp-flash-jetpack |
| **Blocks** | mvp-wire-vlm |
| **Estimated Time** | 1-2 hours |

**Description:**
Pull and configure the Jetson AI Lab VLM container (NanoVLM or LLaVA-tiny). Run test inference on sample images to verify functionality.

**Acceptance Criteria:**
- [ ] Container pulled and running
- [ ] Test inference produces coherent captions
- [ ] GPU memory usage documented
- [ ] Inference latency < 1 second
- [ ] Container startup documented
- [ ] Python wrapper created

**Files to Create/Modify:**
```
src/edgechef/models/__init__.py
src/edgechef/models/vlm_wrapper.py
src/edgechef/models/model_config.py
infra/containers/vlm/README.md
infra/containers/vlm/run.sh
tests/unit/test_vlm.py
docs/model-selection.md
```

**Technical Specifications:**
```python
# vlm_wrapper.py interface

class VLMWrapper:
    """Wrapper for VLM inference."""
    
    def __init__(
        self,
        model_name: str = "nanovlm",
        device: str = "cuda",
    ) -> None:
        """Initialize VLM wrapper."""
        ...
    
    def caption(self, image: np.ndarray) -> str:
        """Generate caption for image.
        
        Args:
            image: RGB image as numpy array
            
        Returns:
            One-sentence caption describing the image
        """
        ...
    
    def get_memory_usage(self) -> dict:
        """Return current GPU memory usage."""
        ...
```

**Container Commands:**
```bash
# Pull container
docker pull dustynv/nano_llm:r36.2.0

# Run container
docker run -it --rm \
    --runtime nvidia \
    --network host \
    -v /path/to/models:/models \
    dustynv/nano_llm:r36.2.0

# Test inference
python3 -c "from nano_llm import NanoLLM; ..."
```

---

#### Task: mvp-llm-container

| Field | Value |
|-------|-------|
| **ID** | mvp-llm-container |
| **Title** | Setup LLM Container |
| **Assignee** | Ella |
| **Priority** | P0 — Critical Path |
| **Dependencies** | mvp-flash-jetpack |
| **Blocks** | mvp-llm-prompt |
| **Estimated Time** | 2-3 hours |

**Description:**
Pull TRT-LLM container, load Qwen2.5-1.5B-Instruct INT4, and verify text generation works. Document memory usage and latency.

**Acceptance Criteria:**
- [ ] Container pulled and running
- [ ] Qwen2.5-1.5B-Instruct loaded with INT4 quantization
- [ ] Test generation produces coherent text
- [ ] GPU memory usage < 1GB (leaves room for VLM + CV models)
- [ ] Inference latency < 2 seconds for 100 tokens
- [ ] Container startup documented

**Files to Create/Modify:**
```
src/edgechef/models/llm_wrapper.py
infra/containers/llm/README.md
infra/containers/llm/run.sh
configs/models/llm_config.yaml
tests/unit/test_llm.py
docs/benchmarks/llm_benchmarks.md
```

**Technical Specifications:**
```python
# llm_wrapper.py interface

class LLMWrapper:
    """Wrapper for LLM inference."""
    
    def __init__(
        self,
        model_name: str = "qwen2.5-1.5b-instruct",
        quantization: str = "int4",
        max_tokens: int = 256,
    ) -> None:
        """Initialize LLM wrapper."""
        ...
    
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        context: list[str] | None = None,
    ) -> str:
        """Generate response from LLM.
        
        Args:
            system_prompt: System instructions
            user_prompt: User query
            context: Optional list of prior captions
            
        Returns:
            Generated text response
        """
        ...
    
    def get_memory_usage(self) -> dict:
        """Return current GPU memory usage."""
        ...
```

**Memory Budget:**
- VLM: ~2-3 GB
- LLM: ~0.75 GB (Qwen2.5-1.5B INT4)
- CV Detector: ~0.5 GB
- System overhead: ~0.5 GB
- Total available: 8 GB
- Target usage: < 4.75 GB (3.25 GB buffer for multi-model)

---

#### Task: multi-add-cams (Stretch — Phase 1 if time permits)

| Field | Value |
|-------|-------|
| **ID** | multi-add-cams |
| **Title** | Add Additional Cameras |
| **Assignee** | Ella |
| **Priority** | P2 — Stretch Goal |
| **Dependencies** | multi-deepstream |
| **Blocks** | multi-merge-captions |
| **Estimated Time** | 2-3 hours |

**Description:**
Add second and third webcam as DeepStream source elements. Verify all streams are captured and routed correctly.

**Acceptance Criteria:**
- [ ] Multiple cameras detected and enumerated
- [ ] DeepStream pipeline handles multiple sources
- [ ] Frame rates maintained across all cameras
- [ ] Documentation updated

**Files to Create/Modify:**
```
src/edgechef/models/multi_camera/__init__.py
src/edgechef/models/multi_camera/stream_manager.py
infra/containers/deepstream/README.md
```

---

## 6. Phase 2: MVP Integration and UI

### 6.1 Phase Overview

**Goal:** Wire all components together into a working demo.

**Duration:** 3-5 hours  
**Blockers:** All Phase 1 critical-path tasks must be complete  
**Success Criteria:** End-to-end demo: camera → captions → LLM response → display

### 6.2 Vincent's Tasks (Phase 2)

**Note:** Tasks swapped from Ishrith to Vincent for Phase 2+.

#### Task: mvp-wire-vlm

| Field | Value |
|-------|-------|
| **ID** | mvp-wire-vlm |
| **Title** | Wire Frame Sampler to VLM |
| **Assignee** | Vincent |
| **Priority** | P0 — Critical Path |
| **Dependencies** | mvp-frame-sampler, mvp-vlm-container |
| **Blocks** | mvp-caption-buffer |
| **Estimated Time** | 1-2 hours |

**Description:**
Connect the frame sampler output to the VLM wrapper. Print timestamped captions to terminal for verification.

**Acceptance Criteria:**
- [ ] Frames flow from sampler to VLM
- [ ] Captions printed with timestamps
- [ ] Error handling for inference failures
- [ ] Configurable via settings.yaml
- [ ] Integration test passes

**Files to Create/Modify:**
```
src/edgechef/pipeline/__init__.py
src/edgechef/pipeline/orchestrator.py
src/edgechef/pipeline/frame_router.py
configs/settings.yaml
tests/integration/test_frame_to_caption.py
```

**Technical Specifications:**
```python
# orchestrator.py interface

class PipelineOrchestrator:
    """Coordinates all pipeline components."""
    
    def __init__(self, config: dict) -> None:
        """Initialize orchestrator with config."""
        ...
    
    def start(self) -> None:
        """Start all pipeline components."""
        ...
    
    def stop(self) -> None:
        """Stop all components gracefully."""
        ...
    
    def get_status(self) -> dict:
        """Return status of all components."""
        ...
```

---

#### Task: mvp-caption-buffer

| Field | Value |
|-------|-------|
| **ID** | mvp-caption-buffer |
| **Title** | Implement Caption Ring Buffer |
| **Assignee** | Vincent |
| **Priority** | P0 — Critical Path |
| **Dependencies** | mvp-wire-vlm |
| **Blocks** | mvp-llm-prompt |
| **Estimated Time** | 1-2 hours |

**Description:**
Implement a ring buffer that stores the last 30 timestamped captions. Implement memory compaction (summarize oldest 10 when full).

**Acceptance Criteria:**
- [ ] Stores up to 30 captions with timestamps
- [ ] Oldest entries summarized when buffer full
- [ ] Thread-safe for concurrent access
- [ ] Serializable to JSON for debugging
- [ ] Unit tests with 100% coverage

**Files to Create/Modify:**
```
src/edgechef/pipeline/caption_buffer.py
tests/unit/test_caption_buffer.py
```

**Technical Specifications:**
```python
# caption_buffer.py interface

@dataclass
class TimestampedCaption:
    """Caption with timestamp."""
    timestamp: datetime
    caption: str
    is_summary: bool = False

class CaptionBuffer:
    """Thread-safe ring buffer for captions."""
    
    def __init__(
        self,
        max_size: int = 30,
        compaction_threshold: int = 10,
    ) -> None:
        """Initialize buffer."""
        ...
    
    def add(self, caption: str) -> None:
        """Add caption with current timestamp."""
        ...
    
    def get_all(self) -> list[TimestampedCaption]:
        """Get all captions, oldest first."""
        ...
    
    def get_context_string(self) -> str:
        """Format captions for LLM context."""
        ...
    
    def compact(self, summarizer: Callable[[list[str]], str]) -> None:
        """Summarize oldest entries using provided function."""
        ...
    
    def to_json(self) -> str:
        """Serialize buffer to JSON."""
        ...
```

---

#### Task: mvp-integration-test

| Field | Value |
|-------|-------|
| **ID** | mvp-integration-test |
| **Title** | End-to-End Integration Test |
| **Assignee** | Vincent |
| **Priority** | P1 — High |
| **Dependencies** | mvp-tts |
| **Blocks** | None (end of phase) |
| **Estimated Time** | 1-2 hours |

**Description:**
Conduct full end-to-end test with real cooking scenario. Document results and any issues.

**Acceptance Criteria:**
- [ ] Full pipeline runs for 5+ minutes without crash
- [ ] Captions are relevant to cooking activity
- [ ] LLM responses are helpful and timely
- [ ] Audio output is clear and understandable
- [ ] Performance metrics documented

**Files to Create/Modify:**
```
tests/e2e/test_full_pipeline.py
docs/benchmarks/integration_test_results.md
```

---

### 6.3 Ishrith's Tasks (Phase 2)

**Note:** Tasks swapped from Vincent to Ishrith for Phase 2+.

#### Task: mvp-llm-prompt

| Field | Value |
|-------|-------|
| **ID** | mvp-llm-prompt |
| **Title** | Build LLM Prompt Template |
| **Assignee** | Ishrith |
| **Priority** | P0 — Critical Path |
| **Dependencies** | mvp-caption-buffer, mvp-llm-container |
| **Blocks** | mvp-web-ui |
| **Estimated Time** | 2-3 hours |

**Description:**
Design and implement the LLM prompt structure. Wire caption buffer to LLM for text output. Document prompt engineering decisions.

**Acceptance Criteria:**
- [ ] System prompt with role definition
- [ ] Recipe steps included in context
- [ ] Rolling captions formatted correctly
- [ ] Safety instructions included
- [ ] Response quality verified manually
- [ ] Prompt versioned in configs/prompts/

**Files to Create/Modify:**
```
configs/prompts/system_prompt.txt
configs/prompts/user_prompt_template.txt
src/edgechef/ui/prompt_builder.py      # Ishrith's UI module
tests/unit/test_prompt_builder.py      # Ishrith
docs/prompt-engineering.md
```

**Prompt Structure:**
```
SYSTEM:
You are a helpful cooking assistant. You are observing a user cooking in real-time
through a camera. Your job is to provide timely, helpful guidance.

Recipe being prepared: {recipe_name}
Steps:
{recipe_steps}

Safety rules:
- If you see smoke, flame, or boilover, alert immediately
- Prioritize safety over recipe guidance
- Be concise but clear

CONTEXT (recent observations):
{formatted_captions}

CURRENT OBSERVATION:
{latest_caption}

USER:
What should I do next? Be concise.
```

---

#### Task: mvp-web-ui

| Field | Value |
|-------|-------|
| **ID** | mvp-web-ui |
| **Title** | Stand Up Web UI |
| **Assignee** | Ishrith |
| **Priority** | P0 — Critical Path |
| **Dependencies** | mvp-llm-prompt |
| **Blocks** | mvp-tts |
| **Estimated Time** | 2-3 hours |

**Description:**
Create a simple Flask/FastAPI web UI that displays LLM output, current camera frame, and alert overlays.

**Acceptance Criteria:**
- [ ] Web server runs on port 8080
- [ ] Displays current camera frame
- [ ] Shows LLM guidance text
- [ ] Red banner overlay for hazard alerts
- [ ] Responsive design (works on tablet)
- [ ] WebSocket for real-time updates

**Files to Create/Modify:**
```
src/edgechef/ui/__init__.py
src/edgechef/ui/app.py
src/edgechef/ui/routes.py
src/edgechef/ui/templates/base.html
src/edgechef/ui/templates/index.html
src/edgechef/ui/templates/alerts.html
src/edgechef/ui/static/css/style.css
src/edgechef/ui/static/js/main.js
tests/unit/test_ui.py
```

**Technical Specifications:**
```python
# app.py interface

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

app = FastAPI(title="EdgeChef")

# Routes:
# GET  /              — Main UI page
# GET  /api/status    — Pipeline status JSON
# GET  /api/guidance  — Latest LLM guidance
# WS   /ws            — WebSocket for real-time updates
```

**UI Layout:**
```
+------------------------------------------+
|  EdgeChef                    [Recipe: v] |
+------------------------------------------+
|                    |                     |
|   Camera Feed      |   LLM Guidance      |
|   (640x480)        |   (scrolling text)  |
|                    |                     |
+------------------------------------------+
|  [ALERT BANNER - red, only when active]  |
+------------------------------------------+
|  Status: Running | FPS: 0.5 | Mem: 6.2GB |
+------------------------------------------+
```

---

#### Task: mvp-tts

| Field | Value |
|-------|-------|
| **ID** | mvp-tts |
| **Title** | Add TTS Output |
| **Assignee** | Ishrith |
| **Priority** | P1 — High |
| **Dependencies** | mvp-web-ui |
| **Blocks** | mvp-integration-test |
| **Estimated Time** | 1-2 hours |

**Description:**
Integrate text-to-speech output triggered by LLM responses. Use piper-tts or espeak.

**Acceptance Criteria:**
- [ ] TTS speaks LLM guidance
- [ ] Configurable voice and speed
- [ ] Queue system prevents overlapping speech
- [ ] Can be muted via UI
- [ ] Works with 3.5mm audio output

**Files to Create/Modify:**
```
src/edgechef/audio/__init__.py
src/edgechef/audio/tts.py
src/edgechef/audio/audio_player.py
configs/settings.yaml  # Add TTS config section
tests/unit/test_audio.py
```

**Dependencies to Add:**
```
# requirements.txt
piper-tts>=1.2.0
```

---

### 6.4 Ella's Tasks (Phase 2)

#### Task: multi-batch-infer

| Field | Value |
|-------|-------|
| **ID** | multi-batch-infer |
| **Title** | Configure Batched Inference |
| **Assignee** | Ella |
| **Priority** | P2 — Stretch Goal |
| **Dependencies** | mvp-vlm-container, cv-train-detector |
| **Blocks** | multi-merge-captions |
| **Estimated Time** | 2-3 hours |

**Description:**
Configure batched inference for VLM + CV detector to maximize GPU utilization.

**Acceptance Criteria:**
- [ ] Batch size optimized for memory
- [ ] Throughput improved over sequential
- [ ] Latency stays within targets
- [ ] Benchmarks documented

**Files to Create/Modify:**
```
src/edgechef/models/multi_camera/batch_inference.py
docs/benchmarks/batch_inference.md
notebooks/experiments/batch_optimization.ipynb
```

---

#### Task: multi-merge-captions

| Field | Value |
|-------|-------|
| **ID** | multi-merge-captions |
| **Title** | Merge Multi-Camera Captions |
| **Assignee** | Ella |
| **Priority** | P2 — Stretch Goal |
| **Dependencies** | multi-batch-infer |
| **Blocks** | multi-e2e-test |
| **Estimated Time** | 2-3 hours |

**Description:**
Merge captions from multiple camera angles into unified LLM context.

**Acceptance Criteria:**
- [ ] Captions tagged with camera ID
- [ ] Temporal alignment across cameras
- [ ] Deduplication of redundant observations
- [ ] Context format documented

**Files to Create/Modify:**
```
src/edgechef/models/multi_camera/caption_merger.py
configs/prompts/multi_camera_prompt.txt
tests/unit/test_caption_merger.py
```

---

#### Task: multi-e2e-test

| Field | Value |
|-------|-------|
| **ID** | multi-e2e-test |
| **Title** | Multi-Camera E2E Test |
| **Assignee** | Ella |
| **Priority** | P2 — Stretch Goal |
| **Dependencies** | multi-merge-captions |
| **Blocks** | None |
| **Estimated Time** | 1-2 hours |

**Description:**
End-to-end test with multiple camera angles.

**Acceptance Criteria:**
- [ ] All cameras captured simultaneously
- [ ] Merged context produces coherent guidance
- [ ] Performance metrics documented

**Files to Create/Modify:**
```
tests/e2e/test_multi_camera.py
docs/benchmarks/multi_camera_results.md
```

---

## 7. Phase 3: CV Safety System

### 7.1 Phase Overview

**Goal:** Implement fast-path CV hazard detection with immediate alerts.

**Duration:** 2-4 hours  
**Blockers:** cv-train-detector must be complete  
**Success Criteria:** Hazards detected in < 200ms with visual + audio alert

### 7.2 Vincent's Tasks (Phase 3)

**Note:** Tasks swapped from Ishrith to Vincent for Phase 3.

#### Task: cv-integrate-detector

| Field | Value |
|-------|-------|
| **ID** | cv-integrate-detector |
| **Title** | Integrate CV Detector into Pipeline |
| **Assignee** | Vincent |
| **Priority** | P0 — Critical Path |
| **Dependencies** | cv-train-detector |
| **Blocks** | cv-ui-alert |
| **Estimated Time** | 2-3 hours |

**Description:**
Add CV detector to frame sampler pipeline running in parallel thread. Feed frames at 2 fps to detector.

**Acceptance Criteria:**
- [ ] Detector runs in parallel thread
- [ ] Frame rate: 2 fps for fast path
- [ ] Detection results published to event bus
- [ ] Latency < 50ms per frame
- [ ] Memory usage acceptable

**Files to Create/Modify:**
```
src/edgechef/pipeline/orchestrator.py  # Add CV path
src/edgechef/pipeline/frame_router.py  # Route to CV
tests/integration/test_cv_pipeline.py
```

---

#### Task: cv-ui-alert

| Field | Value |
|-------|-------|
| **ID** | cv-ui-alert |
| **Title** | Wire CV Alert to UI |
| **Assignee** | Vincent |
| **Priority** | P1 — High |
| **Dependencies** | cv-integrate-detector |
| **Blocks** | cv-hazard-test |
| **Estimated Time** | 1-2 hours |

**Description:**
Wire CV detector output to web UI red-banner alert. Alert should appear immediately on detection.

**Acceptance Criteria:**
- [ ] Red banner appears on hazard detection
- [ ] Banner shows hazard type (smoke, flame, etc.)
- [ ] Banner auto-dismisses after hazard clears
- [ ] End-to-end latency < 200ms

**Files to Create/Modify:**
```
src/edgechef/pipeline/orchestrator.py  # Wire alert
src/edgechef/ui/routes.py              # UI integration (coordinate with Ishrith)
```

**Note:** Coordinate with Ishrith on UI changes — Vincent handles pipeline, Ishrith handles UI template/JS.

---

### 7.3 Ishrith's Tasks (Phase 3)

**Note:** Tasks swapped from Vincent to Ishrith for Phase 3.

#### Task: cv-audio-alert

| Field | Value |
|-------|-------|
| **ID** | cv-audio-alert |
| **Title** | Wire CV Alert to Audio |
| **Assignee** | Ishrith |
| **Priority** | P1 — High |
| **Dependencies** | cv-integrate-detector |
| **Blocks** | cv-hazard-test |
| **Estimated Time** | 1-2 hours |

**Description:**
Wire CV detector output to immediate audio alert. Use distinctive alarm sound.

**Acceptance Criteria:**
- [ ] Audio alert plays on hazard detection
- [ ] Different sounds for different hazards
- [ ] Interrupts TTS if needed
- [ ] Volume configurable

**Files to Create/Modify:**
```
src/edgechef/audio/alert_sounds.py
src/edgechef/safety/alert_manager.py
configs/settings.yaml  # Alert sound config
data/sounds/           # Alert sound files
```

---

#### Task: cv-hazard-test

| Field | Value |
|-------|-------|
| **ID** | cv-hazard-test |
| **Title** | Test Hazard Scenarios |
| **Assignee** | Ishrith |
| **Priority** | P1 — High |
| **Dependencies** | cv-ui-alert, cv-audio-alert |
| **Blocks** | None |
| **Estimated Time** | 1-2 hours |

**Description:**
Test with simulated hazard scenarios. Document detection accuracy and latency.

**Acceptance Criteria:**
- [ ] Test all hazard types
- [ ] Measure detection accuracy
- [ ] Measure end-to-end latency
- [ ] Document false positive/negative rates

**Files to Create/Modify:**
```
tests/e2e/test_hazard_detection.py
docs/benchmarks/hazard_detection_results.md
data/test_scenarios/  # Test images/videos
```

---

## 8. Phase 4: Polish and Stretch Goals

### 8.1 Phase Overview

**Goal:** Add polish features if time permits.

**Duration:** As time allows  
**Blockers:** All Phase 3 tasks must be complete  
**Success Criteria:** Enhanced demo with recipe selection, timers, or speech input

### 8.2 Ishrith's Tasks (Phase 4)

#### Task: polish-recipe-ui

| Field | Value |
|-------|-------|
| **ID** | polish-recipe-ui |
| **Title** | Recipe Selection UI |
| **Assignee** | Ishrith |
| **Priority** | P3 — Stretch |
| **Dependencies** | mvp-integration-test |
| **Blocks** | None |
| **Estimated Time** | 1-2 hours |

**Description:**
Let user choose recipe from preloaded list in UI.

**Acceptance Criteria:**
- [ ] Dropdown/list of available recipes
- [ ] Recipe changes update LLM context
- [ ] Current recipe displayed in UI

**Files to Create/Modify:**
```
src/edgechef/ui/routes.py              # Recipe switching (Ishrith)
src/edgechef/ui/templates/recipe.html  # Recipe selection UI (Ishrith)
configs/recipes/                       # Coordinate with Ella
```

---

### 8.3 Vincent's Tasks (Phase 4)

#### Task: polish-recording

| Field | Value |
|-------|-------|
| **ID** | polish-recording |
| **Title** | Video Recording |
| **Assignee** | Vincent |
| **Priority** | P3 — Stretch |
| **Dependencies** | mvp-integration-test |
| **Blocks** | None |
| **Estimated Time** | 2-3 hours |

**Description:**
Store annotated cooking session video to disk.

**Acceptance Criteria:**
- [ ] Video saved with timestamps
- [ ] Captions/guidance overlaid or in sidecar
- [ ] Configurable output directory
- [ ] File naming convention documented

**Files to Create/Modify:**
```
src/edgechef/capture/video_recorder.py
src/edgechef/ui/templates/index.html  # Recording button (coordinate with Ishrith)
configs/settings.yaml                 # Recording config
```

---

### 8.4 Ella's Tasks (Phase 4)

#### Task: polish-timer

| Field | Value |
|-------|-------|
| **ID** | polish-timer |
| **Title** | Cooking Timer Integration |
| **Assignee** | Ella |
| **Priority** | P3 — Stretch |
| **Dependencies** | mvp-integration-test |
| **Blocks** | None |
| **Estimated Time** | 2-3 hours |

**Description:**
LLM can set and manage visual countdown timers.

**Acceptance Criteria:**
- [ ] Timer can be set via LLM response
- [ ] Visual countdown in UI
- [ ] Audio alert when timer expires
- [ ] Multiple concurrent timers supported

**Files to Create/Modify:**
```
src/edgechef/models/llm_wrapper.py    # Timer parsing
src/edgechef/ui/routes.py             # Coordinate with Ishrith
src/edgechef/ui/templates/index.html  # Timer display (coordinate with Ishrith)
configs/prompts/system_prompt.txt     # Timer instructions (coordinate with Ishrith)
```
configs/prompts/system_prompt.txt     # Timer instructions
```

---

#### Task: polish-whisper

| Field | Value |
|-------|-------|
| **ID** | polish-whisper |
| **Title** | Whisper Speech-to-Text |
| **Assignee** | Ella |
| **Priority** | P3 — Stretch |
| **Dependencies** | mvp-integration-test |
| **Blocks** | None |
| **Estimated Time** | 3-4 hours |

**Description:**
Allow user to ask verbal questions routed to LLM.

**Acceptance Criteria:**
- [ ] Microphone capture working
- [ ] Whisper model running on Jetson
- [ ] Transcription routed to LLM
- [ ] Response spoken via TTS

**Files to Create/Modify:**
```
src/edgechef/models/whisper_wrapper.py
infra/containers/whisper/README.md
configs/models/whisper_config.yaml
```

---

## 9. Dependency Graph

```
                              Phase 1
                                 │
         ┌───────────────────────┼───────────────────────┐
         │                       │                       │
         ▼                       ▼                       ▼
  mvp-flash-jetpack        cv-collect-data          (parallel)
         │                       │
         ├───────────┬───────────┼───────────┐
         │           │           │           │
         ▼           ▼           ▼           ▼
  mvp-frame-sampler  mvp-vlm-container  mvp-llm-container  cv-train-detector
         │           │           │           │
         └─────┬─────┘           │           │
               │                 │           │
               ▼                 │           │
         mvp-wire-vlm            │           │
               │                 │           │
               ▼                 │           │
       mvp-caption-buffer        │           │
               │                 │           │
               ├─────────────────┘           │
               │                             │
               ▼                             │
         mvp-llm-prompt                      │
               │                             │
               ▼                             │
          mvp-web-ui                         │
               │                             │
               ▼                             │
           mvp-tts ◄─────────────────────────┤
               │                             │
               ▼                             │
     mvp-integration-test                    │
               │                             │
               │         ┌───────────────────┘
               │         │
               │         ▼
               │   cv-integrate-detector
               │         │
               │    ┌────┴────┐
               │    │         │
               │    ▼         ▼
               │ cv-ui-alert  cv-audio-alert
               │    │         │
               │    └────┬────┘
               │         │
               │         ▼
               │   cv-hazard-test
               │         │
               ▼         ▼
        ┌──────┴─────────┴──────┐
        │      Phase 4          │
        │  (stretch goals)      │
        └───────────────────────┘
```

---

## 10. Merge Order Protocol

### 10.1 Phase 1 Merge Order

All Phase 1 tasks can be merged independently (no code dependencies). Recommended order for cleanliness:

1. **mvp-flash-jetpack** (Ishrith) — foundation, merge first
2. **cv-collect-data** (Vincent) — data only, no code deps
3. **mvp-frame-sampler** (Vincent) — standalone module
4. **mvp-vlm-container** (Ella) — standalone module
5. **mvp-llm-container** (Ella) — standalone module
6. **cv-train-detector** (Vincent) — depends on data, no code deps
7. **multi-deepstream** (Ishrith) — stretch, merge last if done

### 10.2 Phase 2 Merge Order

Phase 2 has strict ordering due to code dependencies:

1. **mvp-wire-vlm** (Ishrith) — depends on sampler + VLM
2. **mvp-caption-buffer** (Ishrith) — depends on wire-vlm
3. **mvp-llm-prompt** (Vincent) — depends on buffer + LLM
4. **mvp-web-ui** (Vincent) — depends on prompt
5. **mvp-tts** (Vincent) — depends on web-ui
6. **mvp-integration-test** (Ishrith) — depends on all above
7. **multi-batch-infer** (Ella) — stretch, independent
8. **multi-merge-captions** (Ella) — stretch, after batch
9. **multi-e2e-test** (Ella) — stretch, last

### 10.3 Phase 3 Merge Order

1. **cv-integrate-detector** (Ishrith) — first
2. **cv-ui-alert** (Ishrith) + **cv-audio-alert** (Vincent) — parallel, coordinate
3. **cv-hazard-test** (Vincent) — last

### 10.4 Merge Checklist

Before merging ANY PR:

- [ ] All CI checks pass (lint, test, type-check)
- [ ] At least one approval from another team member
- [ ] No merge conflicts with main
- [ ] Acceptance criteria verified (checked manually)
- [ ] Documentation updated if required
- [ ] `git pull --rebase origin main` run before final push

---

## 11. Code Review Assignments

### 11.1 Review Matrix

| PR Author | Primary Reviewer | Secondary Reviewer |
|-----------|------------------|-------------------|
| Ishrith   | Vincent          | Ella              |
| Vincent   | Ella             | Ishrith           |
| Ella      | Ishrith          | Vincent           |

### 11.2 Review Checklist

- [ ] Code follows project style (ruff passes)
- [ ] Types are correct (mypy passes)
- [ ] Tests are included and pass
- [ ] No secrets or credentials in code
- [ ] Error handling is appropriate
- [ ] Documentation is updated
- [ ] File ownership is respected

### 11.3 Review SLA

- **Blocking PRs (P0):** Review within 2 hours
- **Normal PRs (P1-P2):** Review within 4 hours
- **Stretch PRs (P3):** Review within 8 hours

---

## 12. Testing Requirements by Task

### 12.1 Unit Test Requirements

| Task | Test File | Coverage Target |
|------|-----------|-----------------|
| mvp-frame-sampler | tests/unit/test_capture.py | 90% |
| mvp-vlm-container | tests/unit/test_vlm.py | 80% |
| mvp-llm-container | tests/unit/test_llm.py | 80% |
| mvp-caption-buffer | tests/unit/test_caption_buffer.py | 100% |
| mvp-web-ui | tests/unit/test_ui.py | 70% |
| mvp-tts | tests/unit/test_audio.py | 70% |

### 12.2 Integration Test Requirements

| Task | Test File | Description |
|------|-----------|-------------|
| mvp-wire-vlm | tests/integration/test_frame_to_caption.py | Frame → VLM → caption |
| mvp-llm-prompt | tests/integration/test_caption_to_guidance.py | Caption → LLM → text |
| cv-integrate-detector | tests/integration/test_cv_pipeline.py | Frame → CV → alert |

### 12.3 E2E Test Requirements

| Task | Test File | Description |
|------|-----------|-------------|
| mvp-integration-test | tests/e2e/test_full_pipeline.py | Full demo flow |
| cv-hazard-test | tests/e2e/test_hazard_detection.py | Hazard scenarios |
| multi-e2e-test | tests/e2e/test_multi_camera.py | Multi-cam flow |

---

## 13. Documentation Requirements by Task

### 13.1 Required Documentation

| Task | Documentation | Location |
|------|---------------|----------|
| mvp-flash-jetpack | Setup guide | infra/jetson/README.md |
| mvp-vlm-container | Container setup | infra/containers/vlm/README.md |
| mvp-llm-container | Container setup | infra/containers/llm/README.md |
| cv-collect-data | Data sources | data/README.md |
| cv-train-detector | Training process | docs/cv-training.md |
| mvp-llm-prompt | Prompt engineering | docs/prompt-engineering.md |

### 13.2 Benchmark Documentation

| Task | Documentation | Location |
|------|---------------|----------|
| mvp-vlm-container | VLM latency/memory | docs/benchmarks/vlm_benchmarks.md |
| mvp-llm-container | LLM latency/memory | docs/benchmarks/llm_benchmarks.md |
| mvp-integration-test | E2E metrics | docs/benchmarks/integration_test_results.md |
| cv-hazard-test | Detection accuracy | docs/benchmarks/hazard_detection_results.md |

---

## 14. Integration Points and Handoffs

### 14.1 Critical Handoffs

| From | To | Interface | Handoff Point |
|------|-----|-----------|---------------|
| mvp-frame-sampler | mvp-wire-vlm | `FrameSampler.get_frame_queue()` | End of Phase 1 |
| mvp-vlm-container | mvp-wire-vlm | `VLMWrapper.caption()` | End of Phase 1 |
| mvp-wire-vlm | mvp-caption-buffer | `TimestampedCaption` dataclass | During Phase 2 |
| mvp-caption-buffer | mvp-llm-prompt | `CaptionBuffer.get_context_string()` | During Phase 2 |
| mvp-llm-container | mvp-llm-prompt | `LLMWrapper.generate()` | End of Phase 1 |
| cv-train-detector | cv-integrate-detector | TensorRT engine file | End of Phase 1 |

### 14.2 Interface Contracts

All interface contracts are defined in the Technical Specifications section of each task. Implementers MUST adhere to these interfaces exactly.

### 14.3 Handoff Protocol

1. **Before handoff:** Notify receiving developer that interface is ready
2. **At handoff:** Both developers verify interface in shared test
3. **After handoff:** Receiving developer owns integration issues

---

## 15. Communication Protocol

### 15.1 Channels

| Channel | Use Case | Response Time |
|---------|----------|---------------|
| GitHub Issues | Task tracking, bugs | 4 hours |
| GitHub PRs | Code review | 2-4 hours |
| Team Chat | Quick questions, blocking issues | 30 minutes |
| Video Call | Architecture decisions, debugging | On-demand |

### 15.2 Daily Sync

- **When:** Beginning of each work session
- **Duration:** 5-10 minutes
- **Format:** Quick standup (what I did, what I'm doing, blockers)

### 15.3 Escalation Path

1. **Try to resolve yourself** (15 minutes)
2. **Ask in team chat** (wait 30 minutes)
3. **Open GitHub issue** (tag assignee)
4. **Video call** (if blocking)
5. **Ishrith makes final decision** (if dispute)

---

## 16. Risk Mitigation

### 16.1 Technical Risks

| Risk | Probability | Impact | Mitigation |
|------|-------------|--------|------------|
| Jetson OOM | Medium | High | Memory budget tracking, INT4 quantization |
| VLM latency too high | Medium | Medium | Switch to smaller model, reduce FPS |
| CV detector inaccurate | Low | High | More training data, ensemble models |
| Container compatibility | Medium | Medium | Pin versions, test early |
| Camera hardware issues | Low | High | Have backup USB camera |

### 16.2 Process Risks

| Risk | Probability | Impact | Mitigation |
|------|-------------|--------|------------|
| Merge conflicts | Low | Low | Strict file ownership |
| Blocked on dependency | Medium | Medium | Clear communication, parallel work |
| Scope creep | Medium | Medium | Strict phase gates |
| Team availability | Low | Medium | Document all work |

### 16.3 Contingency Plans

- **If VLM too slow:** Drop to 0.25 fps, simplify prompt
- **If LLM OOM:** Use smaller model (1B), reduce context window
- **If CV fails:** Use simple threshold-based detection as backup
- **If multi-cam fails:** Present single-camera as complete solution

---

## 17. Progress Tracking

### 17.1 Phase 1 Status

| Task | Assignee | Status | PR | Notes |
|------|----------|--------|-----|-------|
| mvp-flash-jetpack | Vincent | 🟡 In Progress | — | Jetson setup (Vincent has hardware access) |
| mvp-frame-sampler | Vincent | 🟢 Complete | #9 | Merged |
| mvp-vlm-container | Vincent | 🟢 Complete | #9 | Mock implementation merged |
| mvp-llm-container | Vincent | 🟢 Complete | #9 | Mock implementation merged |
| mvp-caption-buffer | Vincent | 🟢 Complete | #9 | Merged (reassigned from Phase 2) |
| mvp-web-ui | Vincent | 🟢 Complete | #9 | Merged (reassigned from Phase 2) |
| mvp-tts | Vincent | 🟢 Complete | #9 | Merged (reassigned from Phase 2) |
| cv-collect-data | Vincent | ⚪ Not Started | — | |
| cv-train-detector | Vincent | ⚪ Not Started | — | |
| multi-deepstream | Vincent | ⚪ Not Started | — | Stretch (Vincent has Jetson access) |

### 17.2 Phase 2 Status

**Note:** Tasks swapped between Ishrith and Vincent starting from Phase 2.

| Task | Assignee | Status | PR | Notes |
|------|----------|--------|-----|-------|
| mvp-wire-vlm | Vincent | ⚪ Not Started | — | Connect real VLM on Jetson |
| mvp-caption-buffer | Vincent | ⚪ Not Started | — | Ring buffer for captions |
| mvp-integration-test | Vincent | ⚪ Not Started | — | E2E integration test |
| mvp-llm-prompt | Ishrith | ⚪ Not Started | — | Real prompt engineering |
| mvp-web-ui | Ishrith | ⚪ Not Started | — | Web UI with real LLM |
| mvp-tts | Ishrith | ⚪ Not Started | — | TTS integration |
| multi-batch-infer | Ella | ⚪ Not Started | — | Stretch |
| multi-merge-captions | Ella | ⚪ Not Started | — | Stretch |
| multi-e2e-test | Ella | ⚪ Not Started | — | Stretch |

### 17.3 Phase 3 Status

**Note:** Tasks swapped between Ishrith and Vincent for Phase 3.

| Task | Assignee | Status | PR | Notes |
|------|----------|--------|-----|-------|
| cv-integrate-detector | Vincent | ⚪ Not Started | — | TensorRT integration |
| cv-ui-alert | Vincent | ⚪ Not Started | — | Pipeline to UI alerts |
| cv-audio-alert | Ishrith | ⚪ Not Started | — | Audio alerts |
| cv-hazard-test | Ishrith | ⚪ Not Started | — | Hazard testing |

### 17.4 Phase 4 Status

| Task | Assignee | Status | PR | Notes |
|------|----------|--------|-----|-------|
| polish-recipe-ui | Ishrith | ⚪ Not Started | — | Stretch |
| polish-recording | Vincent | ⚪ Not Started | — | Stretch |
| polish-timer | Ella | ⚪ Not Started | — | Stretch |
| polish-whisper | Ella | ⚪ Not Started | — | Stretch |

---

## Appendix A: Task Detail Cards

[Full task detail cards are included in the main Phase sections above]

---

## Appendix B: File Path Reference

### Source Code Structure
```
src/edgechef/
├── __init__.py                 # Shared
├── cli.py                      # Ishrith
├── audio/                      # Vincent
│   ├── __init__.py
│   ├── tts.py
│   ├── audio_player.py
│   └── alert_sounds.py
├── capture/                    # Vincent
│   ├── __init__.py
│   ├── frame_sampler.py
│   ├── frame_preprocessor.py
│   ├── camera_config.py
│   └── video_recorder.py
├── models/                     # Ella
│   ├── __init__.py
│   ├── vlm_wrapper.py
│   ├── llm_wrapper.py
│   ├── model_config.py
│   ├── quantization.py
│   ├── whisper_wrapper.py
│   └── multi_camera/
│       ├── __init__.py
│       ├── stream_manager.py
│       ├── caption_merger.py
│       └── batch_inference.py
├── pipeline/                   # Ishrith
│   ├── __init__.py
│   ├── orchestrator.py
│   ├── caption_buffer.py
│   ├── frame_router.py
│   └── integration.py
├── safety/                     # Vincent
│   ├── __init__.py
│   ├── detector.py
│   ├── alert_manager.py
│   └── hazard_types.py
├── ui/                         # Vincent
│   ├── __init__.py
│   ├── app.py
│   ├── routes.py
│   ├── prompt_builder.py
│   ├── templates/
│   └── static/
└── utils/                      # Ishrith
    ├── __init__.py
    ├── config.py
    ├── logging.py
    └── timing.py
```

### Test Structure
```
tests/
├── conftest.py                 # Shared
├── unit/
│   ├── test_capture.py         # Vincent
│   ├── test_safety.py          # Vincent
│   ├── test_ui.py              # Vincent
│   ├── test_audio.py           # Vincent
│   ├── test_models.py          # Ella
│   ├── test_vlm.py             # Ella
│   ├── test_llm.py             # Ella
│   ├── test_prompts.py         # Ella
│   └── test_caption_buffer.py  # Ishrith
├── integration/
│   ├── test_frame_to_caption.py    # Ishrith
│   ├── test_caption_to_guidance.py # Vincent
│   ├── test_cv_pipeline.py         # Ishrith
│   ├── test_vlm_inference.py       # Ella
│   ├── test_llm_inference.py       # Ella
│   └── test_multi_camera.py        # Ella
└── e2e/
    ├── test_full_pipeline.py       # Ishrith
    ├── test_hazard_detection.py    # Vincent
    └── test_multi_camera.py        # Ella
```

---

## Appendix C: Git Commands Quick Reference

### Starting a New Task
```bash
# Ensure you're on latest main
git checkout main
git pull origin main

# Create feature branch
git checkout -b feat/mvp-frame-sampler-opencv-capture

# Make changes, commit frequently
git add src/edgechef/capture/
git commit -m "add frame sampler with configurable fps"

# Push to remote
git push -u origin feat/mvp-frame-sampler-opencv-capture
```

### Before Opening PR
```bash
# Rebase on latest main
git fetch origin
git rebase origin/main

# If conflicts, resolve and continue
git add .
git rebase --continue

# Force push (safe for feature branches)
git push --force-with-lease

# Open PR on GitHub
```

### Reviewing a PR
```bash
# Fetch PR branch
git fetch origin pull/123/head:pr-123
git checkout pr-123

# Run tests
pytest tests/ -v
ruff check src/

# Return to main
git checkout main
```

### After PR Merged
```bash
# Update local main
git checkout main
git pull origin main

# Delete local feature branch
git branch -d feat/mvp-frame-sampler-opencv-capture

# Delete remote feature branch (if not auto-deleted)
git push origin --delete feat/mvp-frame-sampler-opencv-capture
```

---

## Document History

| Version | Date | Author | Changes |
|---------|------|--------|---------|
| 1.0 | 2026-04-04 | Ishrith | Initial task breakdown |
| 2.0 | 2026-04-04 | Copilot | Comprehensive expansion with file ownership, merge order, and all specifications |

---

**This document is the single source of truth for all task assignments and coordination.**

**All team members must read this document completely before starting work.**

_Last updated: 2026-04-04_
