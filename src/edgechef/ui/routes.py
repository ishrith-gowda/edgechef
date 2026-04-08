"""api routes and sse endpoints for the edgechef web ui."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.templating import Jinja2Templates

from edgechef.audio.audio_player import AudioPlayer
from edgechef.audio.tts import BaseTTS

if TYPE_CHECKING:
    from edgechef.models.llm_reasoner import ReasoningResult
    from edgechef.pipeline.cooking_pipeline import CookingPipeline, PipelineState
    from edgechef.safety.detector import DetectionResult


_ALERT_MESSAGES: dict[str, str] = {
    "smoke": "Smoke detected — check your pan immediately!",
    "fire": "Fire detected — move away and take action now!",
    "boilover": "Boiling over — reduce heat immediately!",
    "empty_pan": "Unattended heat detected — pan appears empty!",
}


def _alert_message(hazard_type: str) -> str:
    return _ALERT_MESSAGES.get(hazard_type, f"Hazard detected: {hazard_type}")


def create_router(
    pipeline: CookingPipeline,
    tts: BaseTTS,
    templates: Jinja2Templates,
) -> APIRouter:
    """create the api router with all endpoints.

    args:
        pipeline: running CookingPipeline instance
        tts: tts backend
        templates: jinja2 template engine

    returns:
        configured APIRouter
    """
    router = APIRouter()
    player = AudioPlayer(tts)

    # register guidance callback so TTS fires on new LLM output
    def _on_guidance_tts(result: ReasoningResult) -> None:
        player.enqueue(result.text)

    pipeline.add_guidance_callback(_on_guidance_tts)

    # alert audio: immediate, distinct from the TTS queue
    def _play_alert_audio(text: str) -> None:
        """speak alert text immediately on a dedicated thread, bypassing the TTS queue."""
        tts.speak_async(text)

    def _on_alert(result: DetectionResult) -> None:
        _push_event(
            "alert",
            {
                "type": result.hazard.value,
                "confidence": round(result.confidence, 3),
                "message": _alert_message(result.hazard.value),
            },
        )
        _play_alert_audio(_alert_message(result.hazard.value))

    pipeline.add_alert_callback(_on_alert)

    # ------------------------------------------------------------------
    # sse subscriber management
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

    # push caption updates via SSE too
    def _on_caption_sse(result: object) -> None:
        _push_event("caption", {"text": result.caption, "latency_ms": result.latency_ms})  # type: ignore[attr-defined]

    pipeline.add_caption_callback(_on_caption_sse)

    # ------------------------------------------------------------------
    # routes
    # ------------------------------------------------------------------

    @router.get("/", response_class=HTMLResponse)
    async def index(request: Request) -> HTMLResponse:
        """serve the main ui page."""
        return templates.TemplateResponse(request, "index.html")

    @router.get("/api/state")
    async def get_state() -> dict:
        """return current pipeline state as json."""
        state: PipelineState = pipeline.state
        alert = state.latest_alert
        return {
            "latest_caption": state.latest_caption,
            "latest_guidance": state.latest_guidance,
            "latest_alert": {
                "type": alert.hazard.value,
                "confidence": round(alert.confidence, 3),
                "message": _alert_message(alert.hazard.value),
                "timestamp": alert.timestamp,
            } if alert is not None else None,
            "caption_latency_ms": round(state.caption_latency_ms, 1),
            "llm_latency_ms": round(state.llm_latency_ms, 1),
            "frame_count": state.frame_count,
            "is_running": state.is_running,
            "last_updated": state.last_updated,
            "is_muted": player.is_muted,
            "recipe": pipeline._prompt_builder.recipe_state(),  # noqa: SLF001
        }

    @router.get("/api/events")
    async def events() -> StreamingResponse:
        """server-sent events stream for real-time updates."""

        async def generator() -> AsyncGenerator[str, None]:
            q: asyncio.Queue[str] = asyncio.Queue(maxsize=20)
            _subscribers.append(q)
            try:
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
                        yield ": keepalive\n\n"
            finally:
                _subscribers.remove(q)

        return StreamingResponse(
            generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @router.post("/api/advance-step")
    async def advance_step() -> dict:
        """advance to the next recipe step."""
        pipeline._prompt_builder.advance_step()  # noqa: SLF001
        _push_event("recipe", pipeline._prompt_builder.recipe_state())  # noqa: SLF001
        return {"ok": True}

    @router.post("/api/mute")
    async def toggle_mute() -> dict:
        """toggle tts mute state."""
        muted = player.toggle_mute()
        return {"muted": muted}

    @router.get("/api/health")
    async def health() -> dict:
        """health check endpoint."""
        return {"status": "ok", "timestamp": time.time()}

    return router
