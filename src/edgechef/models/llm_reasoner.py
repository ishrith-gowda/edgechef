"""llm reasoner: calls the TensorRT-LLM container for cooking guidance and compaction."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

import httpx


@dataclass
class ReasoningResult:
    """result from LLM inference."""

    text: str
    latency_ms: float
    timestamp: float


class BaseLLMReasoner(ABC):
    """abstract base for LLM reasoners."""

    @abstractmethod
    def reason(self, system_prompt: str, user_message: str) -> ReasoningResult:
        """generate a response given system and user messages.

        args:
            system_prompt: role/context instructions
            user_message: the assembled context + query

        returns:
            reasoning result with guidance text and timing
        """

    @abstractmethod
    def summarize(self, prompt: str) -> str:
        """generate a plain-text summary (used for buffer compaction).

        args:
            prompt: compaction prompt with observations list

        returns:
            summary paragraph
        """


class LLMReasoner(BaseLLMReasoner):
    """calls the TensorRT-LLM container's OpenAI-compatible chat completions API.

    the TensorRT-LLM container (nvidia/tensorrt-llm) exposes a compatible
    endpoint. by default it runs on port 8000; adjust base_url accordingly.

    args:
        base_url: url of the TensorRT-LLM container API
        model: model identifier expected by the container
        max_tokens: maximum tokens in each response
        temperature: sampling temperature
        timeout: http request timeout in seconds
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        model: str = "qwen2.5-1.5b-instruct",
        max_tokens: int = 150,
        temperature: float = 0.7,
        timeout: float = 15.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._client = httpx.Client(timeout=timeout)

    def reason(self, system_prompt: str, user_message: str) -> ReasoningResult:
        """call the LLM with structured system + user messages.

        raises:
            httpx.HTTPError: if the container request fails
        """
        t0 = time.perf_counter()
        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            "max_tokens": self._max_tokens,
            "temperature": self._temperature,
        }

        response = self._client.post(f"{self._base_url}/v1/chat/completions", json=payload)
        response.raise_for_status()
        data = response.json()
        text = data["choices"][0]["message"]["content"].strip()

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return ReasoningResult(text=text, latency_ms=latency_ms, timestamp=time.time())

    def summarize(self, prompt: str) -> str:
        """call the LLM for a compaction summary (no system prompt needed)."""
        result = self.reason(system_prompt="You are a concise summarizer.", user_message=prompt)
        return result.text

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> LLMReasoner:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class MockLLMReasoner(BaseLLMReasoner):
    """stub reasoner for testing and offline development."""

    RESPONSES = [
        "Water is heating nicely. Add a pinch of salt while you wait for the boil.",
        "Pasta looks good in the water. Stir gently to prevent sticking.",
        "Oil is shimmering — perfect temperature. Add garlic now and watch it closely.",
        "Garlic looks fragrant. Add your crushed tomatoes before it starts to brown.",
        "Sauce is simmering well. Keep the heat medium-low for the next 15 minutes.",
        "Looking good! Time to drain the pasta. Reserve half a cup of pasta water first.",
        "Combine pasta with sauce and toss. Add a splash of pasta water if it looks dry.",
        "Great job! Remove from heat and add fresh basil. Season to taste.",
    ]

    def __init__(self, latency_ms: float = 100.0) -> None:
        self._latency_ms = latency_ms
        self._index = 0

    def reason(self, system_prompt: str, user_message: str) -> ReasoningResult:  # noqa: ARG002
        text = self.RESPONSES[self._index % len(self.RESPONSES)]
        self._index += 1
        return ReasoningResult(text=text, latency_ms=self._latency_ms, timestamp=time.time())

    def summarize(self, prompt: str) -> str:  # noqa: ARG002
        return (
            "Earlier, the cook prepared the workspace, "
            "began heating oil, and started chopping vegetables."
        )
