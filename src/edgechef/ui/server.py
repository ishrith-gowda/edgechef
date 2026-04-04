"""web ui server: fastapi app serving live pipeline state via SSE and REST."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import AsyncGenerator
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse

from edgechef.audio.tts import BaseTTS, NullTTS
from edgechef.models.llm_reasoner import ReasoningResult
from edgechef.pipeline.cooking_pipeline import CookingPipeline, PipelineState

TEMPLATES_DIR = Path(__file__).parent / "templates"


def create_app(pipeline: CookingPipeline, tts: BaseTTS | None = None) -> FastAPI:
    """create and configure the FastAPI application.

    args:
        pipeline: running CookingPipeline instance
        tts: optional tts backend (speaks guidance aloud)

    returns:
        configured FastAPI app
    """
    app = FastAPI(title="EdgeChef", version="0.1.0")

    _tts = tts or NullTTS()

    # register guidance callback so TTS fires on new LLM output
    def _on_guidance(result: ReasoningResult) -> None:
        _tts.speak_async(result.text)

    pipeline.add_guidance_callback(_on_guidance)

    # ------------------------------------------------------------------
    # SSE event queue — guidance and captions are pushed here
    # ------------------------------------------------------------------
    _subscribers: list[asyncio.Queue[str]] = []

    def _push_event(event_type: str, data: dict) -> None:
        payload = f"event: {event_type}\ndata: {json.dumps(data)}\n\n"
        for q in list(_subscribers):
            with contextlib.suppress(asyncio.QueueFull):
                q.put_nowait(payload)

    def _on_guidance_sse(result: ReasoningResult) -> None:
        _push_event("guidance", {"text": result.text, "latency_ms": result.latency_ms})

    pipeline.add_guidance_callback(_on_guidance_sse)

    # ------------------------------------------------------------------
    # routes
    # ------------------------------------------------------------------

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return (TEMPLATES_DIR / "index.html").read_text()

    @app.get("/api/state")
    async def get_state() -> dict:
        """return current pipeline state as JSON."""
        state: PipelineState = pipeline.state
        return {
            "latest_caption": state.latest_caption,
            "latest_guidance": state.latest_guidance,
            "caption_latency_ms": round(state.caption_latency_ms, 1),
            "llm_latency_ms": round(state.llm_latency_ms, 1),
            "frame_count": state.frame_count,
            "is_running": state.is_running,
            "last_updated": state.last_updated,
        }

    @app.get("/api/events")
    async def events() -> StreamingResponse:
        """server-sent events stream: pushes guidance and caption updates."""

        async def generator() -> AsyncGenerator[str, None]:
            q: asyncio.Queue[str] = asyncio.Queue(maxsize=20)
            _subscribers.append(q)
            try:
                # send initial state immediately
                state = pipeline.state
                state_data = {
                    "latest_guidance": state.latest_guidance,
                    "latest_caption": state.latest_caption,
                }
                yield f"event: state\ndata: {json.dumps(state_data)}\n\n"
                while True:
                    try:
                        msg = await asyncio.wait_for(q.get(), timeout=15.0)
                        yield msg
                    except TimeoutError:
                        # keepalive ping
                        yield ": keepalive\n\n"
            finally:
                _subscribers.remove(q)

        return StreamingResponse(
            generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/advance-step")
    async def advance_step() -> dict:
        """advance to the next recipe step."""
        pipeline._prompt_builder.advance_step()  # noqa: SLF001
        return {"ok": True}

    @app.get("/api/health")
    async def health() -> dict:
        return {"status": "ok", "timestamp": time.time()}

    return app
