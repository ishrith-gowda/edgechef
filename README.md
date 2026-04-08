# edgechef

real-time multimodal cooking assistant for nvidia jetson orin nano.

## overview

edgechef is a research project that validates nvidia's edge ai sdk stack through a practical multimodal application. it ingests live webcam video, generates visual captions via a vlm, reasons over temporal context with an llm, and provides step-by-step cooking guidance through text and audio. a parallel cv fast-path provides sub-200ms safety alerts for hazards like smoke, fire, and boilover.

## quick start

```bash
# clone
git clone https://github.com/ishrith-gowda/edgechef.git
cd edgechef

# setup
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-dev.txt
pre-commit install

# test
pytest

# lint
ruff check src/
```

## architecture

```
webcam (shared input)
    ├── cv detector (tensorrt, ~20ms) ──→ immediate alerts
    └── vlm captioner (moondream2, ~500ms-1s) ──→ caption
                                          │
                        rolling context buffer (last 30 captions)
                                          │
                               llm (ollama/qwen2.5:1.5b) ──→ guidance + tts
```

## documentation

- [prd.md](PRD.md) - product requirements document (1700+ lines)
- [instructions.md](instructions.md) - development workflow
- [docs/architecture.md](docs/architecture.md) - system design
- [docs/research-log.md](docs/research-log.md) - experiment tracking

## team

- ishrith-gowda (lead)
- Resetz (vincent.samuel.tran07@gmail.com)
- ellamosquera2007 (ellamosquera2007@berkeley.edu)

## license

see [LICENSE](LICENSE) for details.
