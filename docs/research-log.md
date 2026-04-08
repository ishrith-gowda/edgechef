# edgechef research log

all research, literature reviews, methodology notes, and experiment results.

---

## 2026-04-04: project initialization

### literature review: vision-language models for cooking

**papers reviewed:**

1. **recipe1m+** (marín et al., 2019)
   - large-scale recipe-image dataset
   - cross-modal embeddings for cooking
   - relevance: training data reference

2. **firenet** (jadon et al., 2020)
   - specialized lightweight fire/smoke detection
   - efficient architecture for edge deployment
   - relevance: cv detector architecture reference

3. **mobilevit** (mehta & rastegari, 2021)
   - lightweight vision transformer
   - mobile-friendly design
   - relevance: vlm architecture considerations

### key insights

- caption-based pipeline is more memory-efficient than raw-frame vlm
- dual-path architecture is novel for edge cooking systems
- int4 quantization is viable for structured guidance tasks

### next steps

- [x] vlm selection: moondream2 @ 2024-05-20 chosen (compatible with dustynv/transformers:r36.2.0, ~4gb fp16)
- [ ] profile memory usage on jetson
- [ ] collect hazard detection training data

---

## experiment template

```markdown
## [date] experiment: [title]

### hypothesis
[expected outcome]

### configuration
- hardware: [...]
- software: [versions]
- parameters: [...]

### procedure
1. [step 1]
2. [step 2]
...

### results
[data tables, plots]

### interpretation
[what this means]

### next steps
[follow-up experiments]
```
