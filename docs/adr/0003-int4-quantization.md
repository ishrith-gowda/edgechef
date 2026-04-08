# adr-0003: llm model selection and quantization

## status

updated (supersedes original int4/tensorrt-llm decision)

## context

the jetson orin nano has 8gb unified memory. we need to fit vlm, llm, and cv models concurrently. full-precision models would exceed memory budget.

the original plan was llama 3.2 3b with int4 quantization via tensorrt-llm. this was abandoned due to:
- awq quantized hf weights are incompatible with the tensorrt-llm 0.12 hlapi (key errors loading model layers)
- the jetson-optimized pip index (`jetson.webredirect.org`) was unavailable for dependency installs
- build complexity and fragility outweighed the potential performance gains

## decision

use `qwen2.5:1.5b` served by ollama (`dustynv/ollama:r36.4.0`):
- ollama handles quantization and model management internally
- qwen2.5:1.5b in q4 format uses ~1.5gb — well within budget
- openai-compatible `/v1/chat/completions` api matches the existing `LLMReasoner` client
- `dustynv/ollama:r36.4.0` has verified gpu support on jetpack 6.2 (r36.4 base)

## alternatives considered

1. **llama 3.2 3b + tensorrt-llm int4**: original plan; abandoned due to awq/hlapi incompatibility
2. **qwen2.5:0.5b**: would fit even smaller but quality may be insufficient for structured cooking guidance
3. **bitsandbytes 4-bit in transformers container**: adds complexity and aarch64 wheel availability risk
4. **cpu-only ollama**: tried as fallback when r36.2.0 crashed on gpu detection; performance unacceptable

## consequences

### positive
- fits within memory budget (~1.5gb for llm, leaving ~4gb for vlm + cv + os)
- simple deployment: ollama manages model download and quantization
- openai-compatible api — no changes needed to `LLMReasoner` client code
- `dustynv/ollama:r36.4.0` runs stably on jetson (r36.2.0 had a fatal `GetGPUInfo()` crash)

### negative
- qwen2.5:1.5b is smaller than the original llama 3.2 3b target
- ollama manages its own model cache (`~/data/models/ollama`) separately from hf cache
- less control over inference parameters compared to tensorrt-llm

## model cache location

ollama models are stored at `~/data/models/ollama` on the host, mounted into the container as `/ollama` with `OLLAMA_MODELS=/ollama`. this prevents re-downloads across container restarts.
