# Phase 2 Kickoff Guide

**Status:** Phase 1 almost complete, Phase 2 ready to start  
**Date:** 2026-04-04

---

## Pre-Phase 2 Checklist

### ✅ Complete
- [x] Frame sampler implemented (Vincent, PR #9)
- [x] Mock VLM/LLM wrappers (Vincent, PR #9)  
- [x] Task assignments finalized (all task swaps complete)
- [x] File ownership map updated

### 🟡 In Progress (BLOCKERS)
- [ ] **Jetson setup complete** (Vincent) — `mvp-flash-jetpack`
- [ ] **Real VLM container running** (Ella) — `mvp-vlm-container`
- [ ] **Real LLM container running** (Ella) — `mvp-llm-container`

**⚠️ Phase 2 cannot start until these 3 tasks are complete.**

---

## Developer-Specific Copilot Prompts

Copy and paste these prompts into your GitHub Copilot CLI to get started:

---

### 🔧 VINCENT (Resetz)

**Your Phase 1 blocker:** Finish Jetson setup

**Copilot Prompt:**
```
i need to finish jetson setup for edgechef (task: mvp-flash-jetpack). 

hardware: nvidia jetson orin nano 8gb
ssh: evi@10.45.48.53 (password: 12345678)
repo: https://github.com/ishrith-gowda/edgechef

steps needed:
1. verify cuda 12.x is working (nvcc --version, nvidia-smi)
2. verify usb camera detected (v4l2-ctl --list-devices)
3. clone edgechef repo on jetson
4. install python dependencies (requirements.txt, requirements-dev.txt)
5. verify all team members can ssh to jetson
6. update infra/jetson/README.md with setup notes

acceptance criteria from TASK_ASSIGNMENTS.md lines 467-475:
- jetpack 6.x installed
- cuda verified
- camera verified  
- network verified (all devs can ssh)
- python 3.10+ available
- documentation updated

once done, post in team chat: "jetson ready - cuda verified, repo cloned"

then i can move to phase 2 pipeline tasks. help me verify everything is working.
```

**Your Phase 2 tasks (once Jetson ready):**
- `mvp-wire-vlm` — Connect frame sampler to VLM
- `mvp-caption-buffer` — Ring buffer for captions
- `mvp-integration-test` — E2E testing

---

### 🤖 ELLA (ellamosquera2007)

**Your Phase 1 blocker:** Pull real VLM/LLM containers on Jetson

**Copilot Prompt:**
```
i need to pull and test real vlm/llm containers for edgechef on jetson orin nano.

jetson ssh: evi@10.45.48.53 (password: 12345678)
repo: https://github.com/ishrith-gowda/edgechef

tasks:
1. mvp-vlm-container (TASK_ASSIGNMENTS.md lines 751-824)
   - pull dustynv/nanovlm:r36.2.0 OR similar vlm container
   - run test inference on sample image
   - verify gpu memory usage < 3gb
   - verify inference latency < 1 second
   - update src/edgechef/models/vlm_wrapper.py to use REAL model (not mock)

2. mvp-llm-container (TASK_ASSIGNMENTS.md lines 826-900)
   - pull dustynv/llama:3.2-3b-instruct-r36.2.0 OR similar llm container
   - run test inference
   - verify gpu memory usage < 5gb
   - update src/edgechef/models/llm_wrapper.py to use REAL model (not mock)

acceptance criteria:
- containers pulled and running
- test inference produces real captions (not "mock caption")
- total gpu memory usage < 7gb (vlm ~2-3gb + llm ~4-5gb)
- inference working end-to-end

files i own:
- src/edgechef/models/vlm_wrapper.py
- src/edgechef/models/llm_wrapper.py
- src/edgechef/models/model_config.py
- infra/containers/vlm/
- infra/containers/llm/

once done, post test inference output showing real caption from vlm.

help me pull the right containers and wire them up to replace the mock implementations.
```

**Your Phase 2 tasks (stretch):**
- `multi-batch-infer` — Batched inference optimization
- `multi-merge-captions` — Multi-camera caption merging

---

### 💻 ISHRITH (you - ishrith-gowda)

**Your Phase 1:** NO TASKS (no Jetson access)

**Your Phase 2 tasks (once Vincent & Ella finish blockers):**

**Copilot Prompt:**
```
i am starting phase 2 ui/prompt work for edgechef. i do NOT have jetson access (vincent has it).

my phase 2 tasks from TASK_ASSIGNMENTS.md:

1. mvp-llm-prompt (lines 1118-1174)
   - design llm prompt template for cooking assistant
   - wire caption buffer to llm
   - include recipe steps, safety rules, rolling captions
   - files: configs/prompts/system_prompt.txt, src/edgechef/ui/prompt_builder.py

2. mvp-web-ui (lines 1176-1244)  
   - fastapi web ui on port 8080
   - display camera feed, llm guidance, alert overlays
   - websocket for real-time updates
   - files: src/edgechef/ui/app.py, routes.py, templates/, static/

3. mvp-tts (lines 1246-1284)
   - integrate piper-tts for audio output
   - queue system for llm responses
   - configurable voice/speed
   - files: src/edgechef/audio/tts.py, audio_player.py

files i own (Phase 2+):
- src/edgechef/ui/* (all ui files)
- src/edgechef/audio/* (all audio files)
- configs/prompts/* (all prompts)

dependencies:
- mvp-llm-prompt depends on: mvp-caption-buffer (vincent), mvp-llm-container (ella)
- mvp-web-ui depends on: mvp-llm-prompt (me)
- mvp-tts depends on: mvp-web-ui (me)

i can start designing prompts while waiting for vincent/ella to finish containers. help me build the prompt template first.
```

---

## 🚦 Phase 2 Execution Order

```
SEQUENTIAL (must wait):
1. Vincent: mvp-flash-jetpack ────┐
2. Ella: mvp-vlm-container        ├──> BLOCKERS CLEAR
3. Ella: mvp-llm-container ───────┘
                                  ↓
4. Vincent: mvp-wire-vlm (connects frame→vlm)
                                  ↓
5. Vincent: mvp-caption-buffer (ring buffer)
                                  ↓
6. Ishrith: mvp-llm-prompt (prompt design) ←── Can START early with mock
                                  ↓
7. Ishrith: mvp-web-ui (ui display)
                                  ↓
8. Ishrith: mvp-tts (audio output)
                                  ↓
9. Vincent: mvp-integration-test (e2e test)
```

---

## 📝 Git Workflow Reminder

**Branch naming:**
```
feat/<task-id>-<short-description>

Examples:
- feat/mvp-wire-vlm-connect-sampler (Vincent)
- feat/mvp-llm-prompt-cooking-assistant (Ishrith)
- feat/mvp-vlm-container-nanovlm (Ella)
```

**Workflow:**
```bash
git checkout main
git pull origin main
git checkout -b feat/<task-id>-<description>
# ... make changes ...
git add .
git commit -m "implement <task-id>"
git push origin feat/<task-id>-<description>
gh pr create --base main --title "<task-id>: <short description>"
```

**Commit format:** lowercase, one line, no bullet points
```
✅ implement mvp-wire-vlm frame to vlm connection
❌ Implement MVP-Wire-VLM
   - Connect frame sampler
   - Add error handling
```

---

## 🎯 Phase 2 Success Criteria

**Definition of Done:**
- Real VLM produces captions from camera frames
- Real LLM produces cooking guidance from captions
- Web UI displays camera feed + guidance + alerts
- TTS speaks LLM responses
- Full pipeline runs for 5+ minutes without crash
- All tests pass, lint clean

**Demo scenario:**
1. Start pipeline on Jetson
2. Point camera at cooking activity
3. VLM captions appear in real-time
4. LLM provides helpful cooking advice
5. UI shows everything, audio speaks guidance

---

## ❓ Questions?

Ask in team chat or tag @ishrith-gowda for coordination.

**Read TASK_ASSIGNMENTS.md for full details:**
- Section 6: Phase 2 task breakdown
- Section 3.2: File ownership map
- Section 10: Merge order protocol
