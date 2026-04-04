# adr-0001: dual-path architecture for safety and guidance

## status

accepted

## context

we need to provide both real-time safety alerts and intelligent cooking guidance. the llm path has latency of 2-5 seconds, which is too slow for safety-critical events like smoke or fire detection.

## decision

implement a dual-path architecture:
1. **fast path**: cv detector running at 2fps with <30ms latency for immediate safety alerts
2. **slow path**: vlm + llm pipeline running at 0.5fps for intelligent guidance

the paths share a single webcam input but operate independently.

## consequences

### positive
- safety alerts within 200ms end-to-end
- llm has time to reason without compromising safety
- clear separation of concerns
- graceful degradation (cv can work without llm)

### negative
- more complex architecture
- need to manage two inference pipelines
- potential for conflicting outputs (cv alert + llm guidance simultaneously)

## mitigations

- cv alerts take visual priority (full-screen overlay)
- llm guidance paused during active alert
- clear audio distinction between alert sounds and tts
