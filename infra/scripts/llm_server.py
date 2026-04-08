#!/usr/bin/env python3
"""LLM HTTP server: OpenAI-compatible /v1/chat/completions backed by TRT-LLM HLAPI."""

from __future__ import annotations

import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from tensorrt_llm.hlapi import LLM, SamplingParams

MODEL_PATH = os.environ.get("LLM_MODEL", "/models/qwen2.5-1.5b-int4")
PORT = int(os.environ.get("LLM_PORT", 8000))

_llm: LLM | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):  # type: ignore[type-arg]
    global _llm
    print(f"loading {MODEL_PATH} …")
    _llm = LLM(model=MODEL_PATH)
    print(f"LLM server ready on port {PORT}")
    yield


app = FastAPI(title="EdgeChef LLM Server", lifespan=lifespan)


class _Message(BaseModel):
    role: str
    content: str


class _ChatRequest(BaseModel):
    messages: list[_Message]
    max_tokens: int = 150
    temperature: float = 0.7
    model: str = "default"


def _format_qwen_prompt(messages: list[_Message]) -> str:
    """format messages using Qwen2 ChatML template."""
    parts = []
    for msg in messages:
        parts.append(f"<|im_start|>{msg.role}\n{msg.content}<|im_end|>")
    parts.append("<|im_start|>assistant\n")
    return "\n".join(parts)


@app.post("/v1/chat/completions")
async def chat_completions(req: _ChatRequest) -> dict[str, Any]:
    prompt = _format_qwen_prompt(req.messages)
    params = SamplingParams(max_tokens=req.max_tokens, temperature=req.temperature)
    outputs = _llm.generate([prompt], params)  # type: ignore[union-attr]
    text = outputs[0].outputs[0].text.strip()

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
    }


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="info")
