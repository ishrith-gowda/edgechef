# adr-0003: int4 quantization for llm

## status

accepted

## context

the jetson orin nano has 8gb unified memory. we need to fit vlm, llm, and cv models concurrently. full-precision models would exceed memory budget.

## decision

use int4 quantization for the llm (llama 3.2 3b):
- reduces model size from ~6gb to ~1.5gb
- enables concurrent inference with vlm and cv
- acceptable quality loss for structured cooking guidance

## alternatives considered

1. **int8 quantization**: larger footprint, better quality
2. **smaller model (1b)**: fits easily but lower quality
3. **offloading**: swap models in/out, adds latency

## consequences

### positive
- fits within 7gb memory budget
- 2x+ speedup from reduced memory bandwidth
- tensorrt-llm has good int4 support

### negative
- some quality degradation
- may struggle with complex reasoning
- requires quantized model preparation

## mitigations

- system prompt carries most reasoning context
- llm role is structured response, not open reasoning
- fallback to 1b model if quality is insufficient
