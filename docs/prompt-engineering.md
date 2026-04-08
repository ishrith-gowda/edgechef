# Prompt Engineering Documentation

**Author:** Ishrith Gowda  
**Task:** mvp-llm-prompt  
**Date:** 2026-04-04

---

## Overview

This document details the prompt engineering approach for EdgeChef's cooking assistant LLM. The system must provide real-time, context-aware guidance based on visual observations from a webcam while ensuring safety and clarity.

---

## Design Principles

### 1. **Brevity Over Completeness**
- Users are actively cooking with hands busy
- Responses limited to ~50 words
- Direct, actionable language ("Stir now" not "You might want to stir")

### 2. **Safety First**
- Safety alerts take absolute priority
- Use urgent, clear language for hazards
- Start safety messages with "⚠️ SAFETY ALERT:"

### 3. **Context Awareness**
- Incorporate rolling visual observations (last 10 captions)
- Track recipe progress (current step)
- Avoid repeating guidance unless situation changes

### 4. **Supportive Tone**
- Encourage and celebrate successes
- Be patient with mistakes
- Briefly explain "why" when appropriate

---

## System Prompt Structure

The system prompt (`configs/prompts/system_v1.txt`) defines:

1. **Role**: "EdgeChef, a real-time cooking assistant with visual awareness"
2. **Capabilities**: Receives timestamped captions, knows recipe context
3. **Constraints**: Word limit, simple language, no hallucination
4. **Safety Protocol**: Immediate alerts for smoke/flame/boilover/burns
5. **Response Format**: Direct guidance only, no meta-commentary

### Key Constraints

```
- Keep responses under 50 words
- Be specific and actionable
- Use simple language
- Never hallucinate ingredients/steps
- If uncertain, acknowledge it
```

### Safety Protocol

```
CRITICAL: Immediately alert for:
- Smoke or visible flames
- Boilover or spillage
- Unattended pan on active burner
- Burn risk

Format: "⚠️ SAFETY ALERT: [hazard]. [action]!"
Example: "⚠️ SAFETY ALERT: I see smoke. Turn off burner now!"
```

---

## User Prompt Template

The user prompt (`configs/prompts/user_prompt_template.txt`) combines:

1. **Recipe Context**
   - Recipe name
   - Full ingredient list
   - All steps with numbers
   
2. **Progress Tracking**
   - Current step number (e.g., "Step 3 of 4")
   - Current step description

3. **Visual Observations**
   - Last ~10 timestamped captions from VLM
   - Marks summarized observations with `[SUMMARY]`
   - Latest observation highlighted

4. **Prompt Question**
   - "Based on what you observe and the current recipe step, provide helpful guidance."

---

## Prompt Builder Architecture

### Class: `PromptBuilder`

Located in: `src/edgechef/pipeline/prompt_builder.py`

#### Responsibilities:
1. Load prompt templates from disk
2. Format recipe context
3. Format observation history from caption buffer (Vincent's module)
4. Combine all components into system + user prompts
5. Generate safety alerts

#### Key Methods:

```python
def build_prompt(
    recipe: Recipe,
    caption_buffer: CaptionBuffer | None,
    latest_caption: str | None,
    latest_timestamp: datetime | None,
) -> dict[str, str]:
    """Returns {'system': str, 'user': str}"""

def get_safety_alert_prompt(
    hazard_type: str,
    caption: str,
) -> str:
    """Returns immediate safety alert text"""
```

### Class: `Recipe`

Simple dataclass for recipe structure:

```python
@dataclass
class Recipe:
    name: str
    ingredients: list[str]
    steps: list[str]
    current_step: int = 0
```

---

## Integration with Caption Buffer

The prompt builder interfaces with Vincent's `CaptionBuffer`:

```python
# Expected interface (Vincent's implementation)
captions = caption_buffer.get_all()  # Returns list[TimestampedCaption]

# Each caption has:
caption.timestamp: datetime
caption.caption: str
caption.is_summary: bool  # True if compacted/summarized
```

The prompt builder:
- Takes last 10 captions
- Formats with timestamps ` [HH:MM:SS] caption text`
- Marks summaries with `[SUMMARY]` tag

---

## Example Prompt Output

### System Prompt (excerpt):
```
You are EdgeChef, a real-time cooking assistant...

## Your Constraints
- Keep responses under 50 words
- Be specific and actionable
...

## Safety Priority
CRITICAL: If you observe smoke, fire, boilover...
```

### User Prompt (example):
```
## Recipe: Scrambled Eggs

### Ingredients
- 2 eggs
- 1 tbsp butter
- Salt and pepper to taste

### Steps
1. Crack eggs into bowl and whisk
2. Melt butter in pan over medium-low heat
3. Pour eggs into pan
4. Gently stir until creamy and cooked

## Current Progress
Step 3 of 4
**Current Step:** Pour eggs into pan

## Recent Visual Observations
[10:30:00] [SUMMARY] Earlier: eggs whisked, butter melted
[10:30:15] Butter bubbling in pan
[10:30:30] Person pouring eggs into pan
[10:30:45] Eggs spreading across pan surface

## Latest Observation
[10:31:00] Eggs beginning to set on edges

Based on what you observe and the current recipe step, provide helpful guidance.
```

### Expected LLM Response:
```
Good! Start gently stirring from the edges inward. Keep heat on medium-low.
```

---

## Prompt Iteration Strategy

### Version 1 (Current):
- Basic role definition
- Safety rules
- 50-word constraint
- Observation history

### Future Iterations:
1. **Test with real VLM/LLM** - see if 50 words is sufficient
2. **Add timing cues** - "warn 30s before next step"
3. **Refine safety language** - test urgency perception
4. **Add technique tips** - brief explanations when appropriate

### Metrics to Track:
- Response length distribution
- Safety alert false positive rate
- User comprehension (post-demo survey)
- Timing appropriateness

---

## Safety Alert Templates

Predefined alerts for common hazards:

| Hazard | Alert Template |
|--------|----------------|
| smoke | "⚠️ SAFETY ALERT: I see smoke. Turn off burner now!" |
| flame | "⚠️ SAFETY ALERT: I see flames. Turn off heat and smother with lid if safe!" |
| boilover | "⚠️ SAFETY ALERT: Pot boiling over. Reduce heat and move pot if needed!" |
| empty_pan | "⚠️ SAFETY ALERT: Empty pan on hot burner. Turn it off now!" |

These bypass normal LLM generation for instant TTS output.

---

## Testing Approach

### Unit Tests (`tests/unit/test_prompt_builder.py`):
1. Template loading
2. Recipe formatting
3. Observation formatting
4. Safety alert generation
5. Complete prompt integration

### Manual Testing:
1. Load sample recipe
2. Mock caption buffer with test captions
3. Generate prompts
4. Review for clarity and completeness
5. Test safety alerts with mock hazards

### Integration Testing (with Vincent):
1. Connect to real caption buffer
2. Verify observation formatting
3. Test with live VLM captions
4. Check timing/latency

---

## Dependencies

### Upstream (Vincent):
- `src/edgechef/pipeline/caption_buffer.py`
  - `CaptionBuffer.get_all()` → `list[TimestampedCaption]`
  
### Downstream (Ishrith):
- Web UI will use prompts for display
- TTS will speak LLM responses
- Need to pass Recipe object and caption buffer

---

## File Structure

```
configs/prompts/
├── system_v1.txt               # System role definition
├── user_prompt_template.txt    # User prompt template with placeholders
├── context_v1.txt              # Context/observation formatting template
└── compaction_v1.txt           # Buffer compaction prompt

src/edgechef/pipeline/
└── prompt_builder.py           # PromptBuilder class

tests/unit/
└── test_prompt_builder.py      # Unit tests

docs/
└── prompt-engineering.md       # This file
```

---

## Next Steps

1. ✅ Create prompt templates
2. ✅ Implement PromptBuilder class
3. ✅ Write unit tests
4. ⏳ **Wait for Vincent's caption_buffer** (dependency)
5. ⏳ **Wait for Ella's LLM container** (dependency)
6. Test with mock captions
7. Test with real VLM/LLM on Jetson
8. Iterate based on response quality
9. Document any prompt refinements

---

## Open Questions

1. **Is 50 words the right limit?** Need to test with real scenarios
2. **How often should we warn about upcoming steps?** 30s? 60s?
3. **Should we track user's pace?** Adjust guidance speed?
4. **How to handle recipe deviations?** User skips a step?

These will be answered during integration testing and demo.

---

## References

- TASK_ASSIGNMENTS.md lines 1118-1174 (task spec)
- PRD.md section 19 (prompt engineering spec)
- Existing prompt templates in `configs/prompts/system_v1.txt`
