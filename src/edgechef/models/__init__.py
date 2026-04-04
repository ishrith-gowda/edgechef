"""model wrappers for vlm, llm, and cv inference."""

from __future__ import annotations

from edgechef.models.llm_reasoner import (
    BaseLLMReasoner,
    LLMReasoner,
    MockLLMReasoner,
    ReasoningResult,
)
from edgechef.models.llm_wrapper import LLMWrapper
from edgechef.models.model_config import LLMConfig, VLMConfig, load_model_config


def __getattr__(name: str) -> object:
    """lazy-load symbols that pull in heavy dependencies (cv2, numpy)."""
    if name in ("BaseCaptioner", "CaptionResult", "MockCaptioner", "VLMCaptioner"):
        from edgechef.models import vlm_captioner  # noqa: PLC0415

        return getattr(vlm_captioner, name)
    if name == "VLMWrapper":
        from edgechef.models.vlm_wrapper import VLMWrapper  # noqa: PLC0415

        return VLMWrapper
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


__all__ = [
    "BaseCaptioner",
    "BaseLLMReasoner",
    "CaptionResult",
    "LLMConfig",
    "LLMReasoner",
    "LLMWrapper",
    "MockCaptioner",
    "MockLLMReasoner",
    "ReasoningResult",
    "VLMCaptioner",
    "VLMConfig",
    "VLMWrapper",
    "load_model_config",
]
