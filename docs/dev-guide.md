# edgechef developer guidelines

> quick reference for team members: vincent (resetz) and ella (ellamosquera2007)

---

## getting started

### 1. clone the repo
```bash
git clone https://github.com/ishrith-gowda/edgechef.git
cd edgechef
```

### 2. local setup (for editing/linting)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
pip install -r requirements-dev.txt
```

### 3. verify setup
```bash
ruff check src/
pytest tests/unit/ -v
```

---

## workflow overview

### branching strategy

| branch | purpose | who merges |
|--------|---------|------------|
| `main` | stable, tested code | pr only (requires review) |
| `feature/<name>` | new features | you create, you merge via pr |
| `fix/<name>` | bug fixes | you create, you merge via pr |
| `experiment/<name>` | research/exploration | you create (can be messy) |

### creating a branch

```bash
# always start from latest main
git checkout main
git pull origin main

# create feature branch
git checkout -b feature/ring-buffer-compaction
```

### naming conventions

- **branches**: `feature/add-safety-detector`, `fix/camera-timeout`, `experiment/int8-quantization`
- **all lowercase**, use hyphens, be descriptive but brief

---

## commits

### format
```
type: short description
```

### types
- `add:` new feature or file
- `fix:` bug fix
- `update:` modification to existing code
- `remove:` deleting code/files
- `refactor:` code restructure (no behavior change)
- `docs:` documentation only
- `test:` adding/updating tests
- `chore:` tooling, deps, config
- `wip:` work in progress (squash before pr)

### examples
```bash
git commit -m "add: ring buffer compaction logic"
git commit -m "fix: camera frame drop on jetson"
git commit -m "test: add unit tests for safety detector"
git commit -m "docs: update readme with setup instructions"
```

### rules
- lowercase only
- single line (50-72 chars ideal)
- no periods at end
- present tense ("add" not "added")
- commit often with small changes

---

## pull requests

### creating a pr

1. push your branch:
   ```bash
   git push origin feature/my-feature
   ```

2. go to github → "compare & pull request"

3. fill out the template:
   - **what**: brief description
   - **why**: motivation
   - **testing**: how you verified it works
   - **checklist**: check all boxes

4. request review from at least one teammate

### pr checklist (before requesting review)

- [ ] code passes lint: `ruff check src/ tests/`
- [ ] code passes format: `ruff format src/ tests/ --check`
- [ ] tests pass locally: `pytest tests/unit/ -v`
- [ ] no hardcoded secrets or credentials
- [ ] docstrings for public functions
- [ ] self-reviewed the diff

### merging

1. wait for ci to pass (green checkmark)
2. wait for at least 1 approval
3. squash and merge (keeps history clean)
4. delete the branch after merge

---

## github issues

### using issues

- **check existing issues first** before starting work
- **assign yourself** when you start working on something
- **link pr to issue**: mention `closes #123` in pr description

### issue labels

| label | meaning |
|-------|---------|
| `priority: critical` | do this first |
| `priority: high` | important |
| `type: bug` | something broken |
| `type: feature` | new functionality |
| `type: experiment` | research task |
| `good first issue` | easy starting point |

---

## jetson development

### connecting to jetson
```bash
ssh evi@10.45.48.53
# password: 12345678
```

### recommended: vs code remote ssh

1. install "remote - ssh" extension
2. add host: `evi@10.45.48.53`
3. connect and open `/home/evi/edgechef`

### syncing code (if editing locally)

from your local machine:
```bash
./infra/scripts/sync-to-jetson.sh
```

### running tests on jetson
```bash
./infra/scripts/run-tests-jetson.sh
```

### starting inference servers on jetson

```bash
# VLM — moondream2 on port 8899
bash infra/jetson/start_vlm.sh

# LLM — Ollama (qwen2.5:1.5b) on port 11434
bash infra/jetson/start_llm.sh
```

### important directories on jetson

| path | what |
|------|------|
| `/home/evi/edgechef` | project code |
| `~/data/models/huggingface` | moondream2 hf cache (mounted into vlm container) |
| `~/data/models/ollama` | ollama model store (mounted into llm container) |
| `~/data/test_images` | test images |
| `~/data/recordings` | session recordings |

---

## task phases (current plan)

### phase 1: mvp (week 1)
- flash jetson, verify cuda
- camera capture working
- vlm container running
- basic text response

### phase 2: cv fast-path (week 2)
- safety detection (fire, knife, hot surface)
- <200ms alert latency
- audio alerts via tts

### phase 3: multi-camera (week 3)
- overhead + stovetop views
- view fusion logic
- context switching

### phase 4: polish (week 4)
- ui refinements
- demo mode
- performance tuning

---

## daily workflow

```bash
# 1. start of day - get latest
git checkout main
git pull origin main

# 2. check assigned issues
# go to github → issues → filter by assignee

# 3. create branch for your task
git checkout -b feature/my-task

# 4. work on code, commit often
git add .
git commit -m "add: initial implementation"

# 5. test locally
ruff check src/
pytest tests/unit/ -v

# 6. push and create pr
git push origin feature/my-task
# go to github → create pr

# 7. address review comments
# commit changes, push again

# 8. merge when approved + ci passes
```

---

## quick commands

```bash
# lint
ruff check src/ tests/

# format
ruff format src/ tests/

# test
pytest tests/unit/ -v

# test with coverage
pytest tests/ --cov=src/edgechef --cov-report=html

# type check
pyright src/

# sync to jetson
./infra/scripts/sync-to-jetson.sh

# run on jetson
./infra/scripts/run-tests-jetson.sh
```

---

## communication

- **github issues**: task tracking, bugs, features
- **pr comments**: code-level discussions
- **slack/discord**: quick questions, coordination

---

## key files to read

1. `PRD.md` - full product requirements (~2000 lines)
2. `instructions.md` - detailed workflow guide
3. `docs/architecture.md` - system design
4. `infra/jetson/README.md` - jetson-specific setup

---

## questions?

reach out to ishrith or check `instructions.md` for detailed documentation.
