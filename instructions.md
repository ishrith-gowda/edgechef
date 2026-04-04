# instructions

this file documents the full research, development, and code review workflow for edgechef. all contributors must read and follow this document completely before contributing.

**repository**: https://github.com/ishrith-gowda/edgechef

**team**:
- ishrith-gowda (lead)
- Resetz / vincent.samuel.tran07@gmail.com
- ellamosquera2007 / ellamosquera2007@berkeley.edu

---

## table of contents

1. [repository structure](#1-repository-structure)
2. [development environment setup](#2-development-environment-setup)
3. [git workflow and branching strategy](#3-git-workflow-and-branching-strategy)
4. [commit conventions](#4-commit-conventions)
5. [pull request process](#5-pull-request-process)
6. [code review requirements](#6-code-review-requirements)
7. [ci/cd pipeline](#7-cicd-pipeline)
8. [testing requirements](#8-testing-requirements)
9. [research and experiment workflow](#9-research-and-experiment-workflow)
10. [agentic ai workflow](#10-agentic-ai-workflow)
11. [documentation standards](#11-documentation-standards)
12. [security practices](#12-security-practices)
13. [issue and task tracking](#13-issue-and-task-tracking)
14. [communication protocols](#14-communication-protocols)
15. [release process](#15-release-process)

---

## 1. repository structure

```
edgechef/
├── .github/                    # github configuration
│   ├── workflows/              # ci/cd workflows
│   │   ├── ci.yml              # main ci pipeline
│   │   ├── security.yml        # security scanning
│   │   └── release.yml         # release automation
│   ├── ISSUE_TEMPLATE/         # issue templates
│   ├── CODEOWNERS              # code ownership
│   ├── dependabot.yml          # dependency updates
│   └── pull_request_template.md
├── configs/                    # configuration files
│   ├── prompts/                # llm prompts (versioned)
│   ├── recipes/                # recipe definitions
│   ├── models/                 # model configurations
│   └── settings.yaml           # app settings
├── docs/                       # documentation
│   ├── architecture.md         # system design
│   ├── research-log.md         # experiment tracking
│   ├── meeting-notes.md        # decision history
│   ├── benchmarks/             # performance data
│   ├── adr/                    # architecture decision records
│   └── user-guide.md           # end-user docs
├── infra/                      # infrastructure
│   ├── containers/             # dockerfiles
│   ├── scripts/                # setup and deploy scripts
│   └── jetson/                 # jetson-specific configs
├── notebooks/                  # experiments and analysis
│   ├── experiments/            # reproducible experiments
│   ├── benchmarks/             # benchmark scripts
│   └── analysis/               # data analysis
├── src/                        # source code
│   ├── edgechef/               # main package
│   │   ├── __init__.py
│   │   ├── capture/            # frame capture
│   │   ├── models/             # model wrappers
│   │   ├── pipeline/           # inference pipeline
│   │   ├── safety/             # hazard detection
│   │   ├── ui/                 # web interface
│   │   ├── audio/              # tts integration
│   │   └── utils/              # utilities
│   └── cli.py                  # command line interface
├── tests/                      # test suite
│   ├── unit/                   # unit tests
│   ├── integration/            # integration tests
│   ├── e2e/                    # end-to-end tests
│   ├── data/                   # test fixtures
│   └── conftest.py             # pytest configuration
├── .env.example                # environment template
├── .gitignore                  # git ignore rules
├── .pre-commit-config.yaml     # pre-commit hooks
├── CONTRIBUTING.md             # contribution guide
├── LICENSE                     # license
├── PRD.md                      # product requirements
├── README.md                   # project overview
├── instructions.md             # this file
├── pyproject.toml              # project config
├── requirements.txt            # production dependencies
├── requirements-dev.txt        # development dependencies
└── SECURITY.md                 # security policy
```

---

## 2. development environment setup

### 2.1 prerequisites

- python 3.10+
- git
- docker (for container testing)
- nvidia gpu with cuda (for local ml testing)
- jetson orin nano (for deployment testing)

### 2.2 initial setup

```bash
# clone repository
git clone https://github.com/ishrith-gowda/edgechef.git
cd edgechef

# create virtual environment
python -m venv .venv
source .venv/bin/activate  # linux/mac
# or: .venv\Scripts\activate  # windows

# install dependencies
pip install -r requirements.txt
pip install -r requirements-dev.txt

# install pre-commit hooks
pre-commit install

# copy environment template
cp .env.example .env
# edit .env with your local settings

# verify setup
pytest tests/unit/ -v
ruff check src/
```

### 2.3 jetson setup

the jetson orin nano is the deployment target. development follows a hybrid workflow.

**quick setup on jetson:**

```bash
# ssh to jetson
ssh evi@10.45.48.53

# clone and setup
git clone https://github.com/ishrith-gowda/edgechef.git
cd edgechef
chmod +x infra/jetson/setup.sh
./infra/jetson/setup.sh
```

**development workflows:**

| workflow | when to use |
|----------|-------------|
| vs code remote ssh | primary development (edit on jetson via ide) |
| local + git sync | when jetson unavailable, push/pull via github |
| rsync | rapid iteration without git commits |

see `infra/jetson/README.md` for detailed jetson setup and workflow documentation.

### 2.4 vs code remote ssh (recommended)

```
1. install "remote - ssh" extension in vs code
2. ctrl+shift+p -> "remote-ssh: connect to host"
3. enter: evi@10.45.48.53
4. enter password when prompted
5. open folder: ~/edgechef
6. all editing happens on jetson with full gpu access
```

### 2.5 sync scripts

```bash
# sync local changes to jetson (from local machine)
./infra/scripts/sync-to-jetson.sh

# run tests on jetson (from local machine)
./infra/scripts/run-tests-jetson.sh

# run benchmarks on jetson (from local machine)
./infra/scripts/run-benchmarks-jetson.sh
```

---

## 3. git workflow and branching strategy

### 3.1 branch naming

| prefix | purpose | example |
|--------|---------|---------|
| `main` | production-ready code | - |
| `feat/` | new features | `feat/caption-buffer` |
| `fix/` | bug fixes | `fix/memory-leak` |
| `exp/` | experiments (may not merge) | `exp/llava-comparison` |
| `docs/` | documentation only | `docs/api-reference` |
| `refactor/` | code refactoring | `refactor/pipeline-structure` |
| `test/` | test additions | `test/cv-detector` |
| `chore/` | maintenance | `chore/update-deps` |

### 3.2 branch lifecycle

```
main (protected)
  │
  ├── feat/frame-sampler ─────────────────────┐
  │     │                                     │
  │     ├── commit: add frame sampler class   │
  │     ├── commit: add rate limiting         │
  │     ├── commit: add unit tests            │
  │     └── commit: update docs               │
  │                                           │
  │   ┌───────────────────────────────────────┘
  │   │ PR #1: feat: add frame sampler
  │   ▼ (review required, ci must pass)
  ├───●────────────────────────────────────────
  │
  ├── fix/camera-disconnect ──────────────────┐
  │     │                                     │
  │     └── commit: handle camera disconnect  │
  │                                           │
  │   ┌───────────────────────────────────────┘
  │   │ PR #2: fix: handle camera disconnect
  │   ▼
  └───●────────────────────────────────────────
```

### 3.3 workflow commands

```bash
# start new feature
git checkout main
git pull origin main
git checkout -b feat/my-feature

# work on feature (multiple commits ok)
git add .
git commit -m "add initial implementation"
git commit -m "add unit tests"
git commit -m "update documentation"

# push and create pr
git push -u origin feat/my-feature
# then create pr via github ui or cli

# after pr approval and merge
git checkout main
git pull origin main
git branch -d feat/my-feature
```

---

## 4. commit conventions

### 4.1 rules (mandatory)

1. **lowercase only** - no capital letters
2. **single line** - no bullets, no multi-line
3. **short but specific** - aim for 50-72 characters
4. **present tense** - "add" not "added"
5. **no period at end**
6. **no issue references in message** - put in pr instead

### 4.2 format

```
<type>: <description>
```

### 4.3 types (prefixes)

| type | when to use |
|------|-------------|
| `add:` | new feature or file |
| `fix:` | bug fix |
| `update:` | modify existing feature |
| `remove:` | delete code or feature |
| `refactor:` | code restructuring |
| `docs:` | documentation only |
| `test:` | test additions/changes |
| `chore:` | maintenance, deps |
| `wip:` | work in progress (squash before pr) |

### 4.4 examples

✅ **good commits**:
```
add: frame sampler with configurable fps
fix: memory leak in caption buffer
update: vlm latency benchmark results
add: wire cv detector to alert overlay
refactor: pipeline to use async processing
docs: add api reference for capture module
test: add unit tests for ring buffer
chore: update tensorrt-llm to v0.9
remove: deprecated frame grabber class
```

❌ **bad commits**:
```
Added frame sampler               # capital letter
add frame sampler.                # period
add frame sampler with configurable fps and also update the docs and fix a bug  # too long
- add frame sampler               # bullet
- add tests                       # multi-line
Fix bug                           # capital, vague
wip                               # not descriptive
update stuff                      # not specific
```

### 4.5 squashing

- squash wip commits before creating pr
- final pr should have clean, logical commits
- use `git rebase -i` to clean up history

---

## 5. pull request process

### 5.1 pr template (required)

every pr must use the template and fill all sections:

```markdown
## summary

- what does this pr do?
- what issues does it close? (use "closes #123")
- what research or references support this?

## changes

- [ ] list specific changes made
- [ ] be explicit about what was added/modified/removed

## testing

- [ ] unit tests added/updated
- [ ] integration tests added/updated
- [ ] manual testing performed

## checklist

- [ ] pr references related issues
- [ ] pr references research docs (if applicable)
- [ ] all ci checks pass
- [ ] code reviewed by at least one other dev
- [ ] documentation updated
- [ ] no secrets or sensitive data committed
- [ ] commit history is clean (no wip commits)
```

### 5.2 pr workflow

1. create branch from `main`
2. make changes with proper commits
3. push branch to origin
4. create pr with filled template
5. request review from team member
6. address review feedback
7. ensure ci passes
8. squash and merge (preferred) or rebase and merge

### 5.3 pr size guidelines

| size | lines changed | review time |
|------|---------------|-------------|
| xs | <50 | minutes |
| s | 50-200 | <1 hour |
| m | 200-500 | 1-2 hours |
| l | 500-1000 | half day |
| xl | >1000 | split into smaller prs |

prefer smaller, focused prs over large omnibus prs.

---

## 6. code review requirements

### 6.1 reviewer responsibilities

- review within 24 hours of request
- check for correctness, security, style
- provide constructive feedback
- approve only when satisfied
- request changes with specific suggestions

### 6.2 review checklist

```markdown
## code quality
- [ ] code is readable and well-structured
- [ ] functions are small and focused
- [ ] naming is clear and consistent
- [ ] no unnecessary complexity
- [ ] no code duplication

## correctness
- [ ] logic is correct
- [ ] edge cases handled
- [ ] error handling is appropriate
- [ ] no obvious bugs

## security
- [ ] no secrets hardcoded
- [ ] input validation present
- [ ] no injection vulnerabilities
- [ ] secure defaults used

## testing
- [ ] tests cover new functionality
- [ ] tests are meaningful (not just coverage)
- [ ] tests pass locally and in ci

## documentation
- [ ] docstrings present for public api
- [ ] complex logic explained
- [ ] readme/docs updated if needed

## performance
- [ ] no obvious performance issues
- [ ] memory usage considered
- [ ] no blocking operations in hot paths
```

### 6.3 required approvals

- all prs require at least 1 approval
- critical paths (safety, core pipeline) require 2 approvals
- codeowners auto-assigned for relevant areas

---

## 7. ci/cd pipeline

### 7.1 pipeline stages

```
┌─────────────────────────────────────────────────────────────────┐
│                       CI/CD PIPELINE                             │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌─────────┐    ┌─────────┐    ┌─────────┐    ┌─────────┐       │
│  │  Lint   │───▶│  Test   │───▶│ Security│───▶│  Build  │       │
│  │ (ruff)  │    │(pytest) │    │(codeql) │    │         │       │
│  └─────────┘    └─────────┘    └─────────┘    └─────────┘       │
│       │              │              │              │             │
│       ▼              ▼              ▼              ▼             │
│  ┌─────────┐    ┌─────────┐    ┌─────────┐    ┌─────────┐       │
│  │ Type    │    │Coverage │    │Dependabot│   │ Deploy  │       │
│  │ Check   │    │ Report  │    │ Alerts   │   │ (manual)│       │
│  └─────────┘    └─────────┘    └─────────┘    └─────────┘       │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### 7.2 required checks (must pass to merge)

| check | tool | purpose |
|-------|------|---------|
| lint | ruff | code style and errors |
| type | pyright | type checking |
| test | pytest | unit and integration tests |
| coverage | pytest-cov | minimum 80% coverage |
| security | codeql | vulnerability scanning |
| secrets | trufflehog | secret detection |

### 7.3 automated actions

| trigger | action |
|---------|--------|
| push to any branch | lint + test |
| pr to main | full ci pipeline |
| merge to main | deploy staging (if applicable) |
| daily schedule | security scan + dependency check |
| release tag | build release artifacts |

---

## 8. testing requirements

### 8.1 test structure

```
tests/
├── unit/                    # isolated unit tests
│   ├── test_ring_buffer.py
│   ├── test_frame_sampler.py
│   └── test_prompt_builder.py
├── integration/             # component integration
│   ├── test_vlm_pipeline.py
│   ├── test_llm_pipeline.py
│   └── test_cv_detector.py
├── e2e/                     # end-to-end scenarios
│   ├── test_cooking_session.py
│   └── test_safety_alerts.py
├── data/                    # test fixtures
│   ├── images/
│   ├── recipes/
│   └── expected/
└── conftest.py              # shared fixtures
```

### 8.2 testing standards

| requirement | standard |
|-------------|----------|
| coverage | minimum 80% for new code |
| naming | `test_<function>_<scenario>` |
| assertions | specific, not just `assertTrue` |
| fixtures | use pytest fixtures for setup |
| mocking | mock external dependencies |
| speed | unit tests < 1s, integration < 10s |

### 8.3 running tests

```bash
# all tests
pytest

# unit tests only
pytest tests/unit/

# with coverage
pytest --cov=src/edgechef --cov-report=html

# specific test
pytest tests/unit/test_ring_buffer.py::test_insertion

# verbose output
pytest -v

# stop on first failure
pytest -x
```

---

## 9. research and experiment workflow

### 9.1 experiment protocol

every experiment must follow this structure:

```markdown
## [date] experiment: [title]

### hypothesis
what do you expect to find?

### configuration
- hardware: [jetson orin nano / other]
- software: [versions]
- parameters: [settings]

### procedure
1. step 1
2. step 2
...

### results
[tables, plots, raw data]

### interpretation
what do results mean?

### next steps
follow-up experiments or actions
```

### 9.2 experiment file naming

```
notebooks/experiments/
├── 2026-04-04_vlm_latency_comparison.ipynb
├── 2026-04-05_int4_quality_evaluation.ipynb
└── 2026-04-06_memory_profiling.ipynb
```

### 9.3 reproducibility requirements

- pin all dependencies in notebook
- set random seeds
- document hardware configuration
- save raw results to `notebooks/experiments/results/`
- commit notebooks with cleared outputs (use nbstripout)

### 9.4 literature review process

1. search arxiv, google scholar, and nvidia docs
2. log findings in `docs/research-log.md`
3. cite sources with links
4. summarize key insights
5. reference in prd or code comments

---

## 10. agentic ai workflow

### 10.1 copilot cli usage

use github copilot cli for:
- code generation with context
- research and literature review
- debugging assistance
- documentation generation
- test case generation

### 10.2 research subagent prompts

#### 10.2.1 literature review prompt

```
you are a research assistant helping with an edge ai cooking assistant project.

task: find and summarize relevant academic papers on [topic].

requirements:
- search arxiv, google scholar, and relevant conferences (cvpr, neurips, etc.)
- summarize each paper in 2-3 sentences
- extract methodology insights applicable to our project
- note any code repositories or datasets mentioned
- prioritize papers from 2022-2026

output format:
## paper: [title]
- authors: [names]
- year: [year]
- summary: [2-3 sentences]
- methodology: [key approach]
- relevance: [how it applies to edgechef]
- links: [paper url, code repo if available]
```

#### 10.2.2 code review prompt

```
you are a senior software engineer reviewing code for a safety-critical edge ai system.

review the following code for:
1. correctness - logic errors, edge cases, race conditions
2. security - injection, secrets, input validation
3. performance - memory leaks, blocking operations, efficiency
4. maintainability - readability, naming, structure
5. safety - fail-safe behavior, error handling

provide specific line-by-line feedback with suggested improvements.
prioritize issues by severity: critical > high > medium > low.

code to review:
[paste code here]
```

#### 10.2.3 architecture review prompt

```
you are a systems architect reviewing the design of an edge ai cooking assistant.

evaluate the following architecture against these criteria:
1. scalability - can it handle increased load?
2. reliability - single points of failure?
3. security - threat vectors?
4. performance - bottlenecks?
5. maintainability - complexity?

architecture description:
[paste architecture details]

provide specific recommendations with rationale.
```

#### 10.2.4 benchmark analysis prompt

```
you are a performance engineer analyzing benchmark results.

given the following benchmark data:
[paste benchmark data]

provide:
1. summary statistics (mean, p50, p90, p99)
2. comparison against targets
3. identification of bottlenecks
4. recommendations for optimization
5. visualization suggestions
```

### 10.3 task delegation patterns

| task type | delegation strategy |
|-----------|---------------------|
| simple lookup | direct copilot query |
| literature review | research subagent with structured prompt |
| code review | code review subagent on pr diff |
| debugging | interactive debugging with copilot |
| architecture | architecture review subagent |
| documentation | docs generation with template |

### 10.4 quality assurance for ai outputs

all ai-generated content must be:
- reviewed by a human before merging
- validated against project requirements
- tested if it's code
- cited if it references external sources

---

## 11. documentation standards

### 11.1 code documentation

```python
def process_frame(frame: np.ndarray, timestamp: float) -> Caption:
    """process a single video frame and generate caption.
    
    args:
        frame: bgr image array of shape (h, w, 3)
        timestamp: unix timestamp of frame capture
        
    returns:
        caption object with text and metadata
        
    raises:
        ValueError: if frame has invalid shape
        RuntimeError: if vlm inference fails
        
    example:
        >>> frame = cv2.imread("test.jpg")
        >>> caption = process_frame(frame, time.time())
        >>> print(caption.text)
        "pan with onions, light browning visible"
    """
    ...
```

### 11.2 architecture decision records (adr)

store in `docs/adr/` with naming: `NNNN-title.md`

```markdown
# adr-0001: use ring buffer for caption storage

## status
accepted

## context
we need to store recent captions for llm context without unbounded memory growth.

## decision
use a fixed-size ring buffer (30 slots) with llm-driven compaction.

## consequences
- bounded memory usage
- some information loss when compacting
- added complexity for compaction logic
```

### 11.3 api documentation

auto-generate from docstrings using pdoc or sphinx.

---

## 12. security practices

### 12.1 secret management

- never commit secrets to repo
- use environment variables for sensitive config
- use `.env` file locally (git-ignored)
- use github secrets for ci/cd

### 12.2 dependency security

- dependabot enabled for automatic updates
- review all dependency changes
- pin exact versions in requirements.txt
- run `pip audit` periodically

### 12.3 code security

- codeql scans on every pr
- no eval() or exec() without explicit justification
- input validation on all external data
- secure defaults (fail closed)

### 12.4 security incident process

1. report privately to team lead
2. assess severity and impact
3. develop and test fix
4. deploy fix
5. post-mortem documentation

---

## 13. issue and task tracking

### 13.1 issue labels

| label | color | meaning |
|-------|-------|---------|
| `bug` | red | something is broken |
| `enhancement` | blue | new feature request |
| `documentation` | yellow | docs improvement |
| `good first issue` | green | beginner-friendly |
| `help wanted` | purple | seeking contributors |
| `priority: critical` | dark red | must fix immediately |
| `priority: high` | orange | fix this sprint |
| `priority: medium` | yellow | scheduled |
| `priority: low` | gray | backlog |
| `wontfix` | black | declined |

### 13.2 issue template usage

- bug report: `.github/ISSUE_TEMPLATE/bug.yml`
- feature request: `.github/ISSUE_TEMPLATE/feature.yml`
- experiment proposal: `.github/ISSUE_TEMPLATE/experiment.yml`

### 13.3 project board workflow

```
backlog → ready → in progress → review → done
```

---

## 14. communication protocols

### 14.1 async communication

- github issues for bugs and features
- github discussions for design decisions
- pr comments for code-specific discussion
- commit messages for change documentation

### 14.2 sync communication

- scheduled stand-ups (if applicable)
- ad-hoc calls for complex issues
- document decisions in `docs/meeting-notes.md`

### 14.3 response time expectations

| channel | expected response |
|---------|-------------------|
| pr review request | <24 hours |
| bug report (critical) | <2 hours |
| bug report (normal) | <24 hours |
| feature discussion | <48 hours |

---

## 15. release process

### 15.1 versioning

use semantic versioning: `MAJOR.MINOR.PATCH`

- MAJOR: breaking changes
- MINOR: new features, backward compatible
- PATCH: bug fixes

### 15.2 release checklist

```markdown
- [ ] all tests pass
- [ ] changelog updated
- [ ] version bumped in pyproject.toml
- [ ] documentation updated
- [ ] security scan clean
- [ ] benchmarks recorded
- [ ] release notes written
- [ ] tag created and pushed
- [ ] release artifacts generated
```

### 15.3 release workflow

```bash
# ensure main is up to date
git checkout main
git pull origin main

# create release branch
git checkout -b release/v1.2.0

# bump version
# edit pyproject.toml, changelog, etc.

# commit and tag
git add .
git commit -m "release: v1.2.0"
git tag v1.2.0

# push
git push origin release/v1.2.0
git push origin v1.2.0

# merge to main via pr
# github actions will build release artifacts
```

---

## appendix a: quick reference

### common commands

```bash
# development
ruff check src/                    # lint
ruff format src/                   # format
pytest                             # test
pytest --cov=src/edgechef          # test with coverage
pyright src/                       # type check

# git
git checkout -b feat/my-feature    # new branch
git add . && git commit -m "msg"   # commit
git push -u origin feat/my-feature # push new branch
git rebase -i HEAD~3               # squash last 3 commits

# pre-commit
pre-commit run --all-files         # run all hooks
pre-commit autoupdate              # update hook versions
```

### environment variables

```bash
# .env file
SENTRY_DSN=                        # sentry error tracking
LOG_LEVEL=DEBUG                    # logging verbosity
MODEL_PATH=/path/to/models         # model directory
CAMERA_DEVICE=0                    # camera index
```

---

## appendix b: troubleshooting

### common issues

| issue | solution |
|-------|----------|
| tests fail locally | `pip install -r requirements-dev.txt` |
| pre-commit fails | `pre-commit run --all-files` then fix issues |
| merge conflicts | `git rebase main` then resolve |
| ci timeout | check for infinite loops or large test data |
| import errors | ensure virtual environment is activated |

---

*last updated: 2026-04-04*
*maintainer: ishrith-gowda*
