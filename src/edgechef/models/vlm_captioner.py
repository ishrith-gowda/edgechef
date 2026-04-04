"""vlm captioner: converts a video frame to a text caption via the VLM container."""

from __future__ import annotations

import base64
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

import cv2
import httpx
import numpy as np


@dataclass
class CaptionResult:
    """result from VLM inference."""

    caption: str
    latency_ms: float
    timestamp: float


class BaseCaptioner(ABC):
    """abstract base for frame captioners."""

    @abstractmethod
    def caption(self, frame: np.ndarray) -> CaptionResult:
        """convert a frame to a text caption.

        args:
            frame: bgr image array of shape (h, w, 3)

        returns:
            caption result with text and timing metadata
        """


class VLMCaptioner(BaseCaptioner):
    """captions frames by calling the Jetson AI Lab VLM container HTTP API.

    the container exposes an OpenAI-compatible /v1/chat/completions endpoint
    with vision support. this class encodes frames as base64 jpeg and sends
    them as image_url content parts.

    args:
        base_url: url of the VLM container API (e.g. "http://localhost:8899")
        prompt: instruction sent with each frame
        max_tokens: maximum tokens in the caption response
        timeout: http request timeout in seconds
    """

    DEFAULT_PROMPT = (
        "Describe what you see in this kitchen scene in one concise sentence. "
        "Focus on: what is being cooked, what stage of cooking it is at, and any "
        "relevant visual details (colour, steam, sizzle). Be factual and brief."
    )

    def __init__(
        self,
        base_url: str = "http://localhost:8899",
        prompt: str = DEFAULT_PROMPT,
        max_tokens: int = 100,
        timeout: float = 10.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._prompt = prompt
        self._max_tokens = max_tokens
        self._client = httpx.Client(timeout=timeout)

    def caption(self, frame: np.ndarray) -> CaptionResult:
        """send frame to VLM container and return caption.

        args:
            frame: bgr image array from OpenCV

        returns:
            CaptionResult with caption text and latency

        raises:
            httpx.HTTPError: if the container request fails
        """
        t0 = time.perf_counter()
        encoded = self._encode_frame(frame)

        payload = {
            "model": "default",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": self._prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{encoded}"},
                        },
                    ],
                }
            ],
            "max_tokens": self._max_tokens,
        }

        response = self._client.post(f"{self._base_url}/v1/chat/completions", json=payload)
        response.raise_for_status()
        data = response.json()
        caption_text = data["choices"][0]["message"]["content"].strip()

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return CaptionResult(caption=caption_text, latency_ms=latency_ms, timestamp=time.time())

    @staticmethod
    def _encode_frame(frame: np.ndarray) -> str:
        """encode a BGR frame as base64 jpeg."""
        _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return base64.b64encode(buf.tobytes()).decode("utf-8")

    def close(self) -> None:
        """close the underlying HTTP client."""
        self._client.close()

    def __enter__(self) -> VLMCaptioner:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class MockCaptioner(BaseCaptioner):
    """stub captioner for testing and offline development.

    returns pre-defined captions from a rotating list.
    """

    DEFAULT_CAPTIONS = [
        "cutting board with onions and a knife on the counter",
        "hands chopping onions on a wooden cutting board",
        "pan on the stove with blue flame visible, oil shimmering",
        "onions being added to the heated pan, light sizzle",
        "onions in pan showing light golden browning, steam rising",
        "crushed tomatoes poured into the pan with onions",
        "red sauce simmering gently in the pan",
        "pot of water on stove beginning to bubble",
        "rolling boil in the large pot, steam rising",
        "pasta added to the boiling water",
    ]

    def __init__(self, captions: list[str] | None = None, latency_ms: float = 50.0) -> None:
        self._captions = captions or self.DEFAULT_CAPTIONS
        self._latency_ms = latency_ms
        self._index = 0

    def caption(self, frame: np.ndarray) -> CaptionResult:  # noqa: ARG002
        text = self._captions[self._index % len(self._captions)]
        self._index += 1
        return CaptionResult(caption=text, latency_ms=self._latency_ms, timestamp=time.time())
