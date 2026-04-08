"""unit tests for the edgechef web ui (app, routes, templates)."""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from types import ModuleType
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from edgechef.audio.tts import NullTTS

# ---------------------------------------------------------------------------
# stub PipelineState so we don't import the real one (which needs cv2/numpy)
# ---------------------------------------------------------------------------


@dataclass
class _PipelineState:
    latest_caption: str = ""
    latest_guidance: str = ""
    latest_alert: object = None
    caption_latency_ms: float = 0.0
    llm_latency_ms: float = 0.0
    frame_count: int = 0
    is_running: bool = False
    last_updated: float = field(default_factory=time.time)


def _ensure_pipeline_stub() -> None:
    """inject a stub pipeline module so ui.app can be imported without cv2."""
    if "edgechef.pipeline.cooking_pipeline" in sys.modules:
        return
    mod = ModuleType("edgechef.pipeline.cooking_pipeline")
    mod.CookingPipeline = MagicMock  # type: ignore[attr-defined]
    mod.PipelineConfig = MagicMock  # type: ignore[attr-defined]
    mod.PipelineState = _PipelineState  # type: ignore[attr-defined]
    sys.modules.setdefault("edgechef.pipeline.cooking_pipeline", mod)

    # also ensure parent package exists
    if "edgechef.pipeline" not in sys.modules:
        pkg = ModuleType("edgechef.pipeline")
        pkg.CookingPipeline = MagicMock  # type: ignore[attr-defined]
        pkg.PipelineConfig = MagicMock  # type: ignore[attr-defined]
        pkg.PipelineState = _PipelineState  # type: ignore[attr-defined]
        sys.modules["edgechef.pipeline"] = pkg

    # stub capture module and its sub-imports
    for name in (
        "edgechef.capture",
        "edgechef.capture.frame_sampler",
        "edgechef.models.llm_reasoner",
        "edgechef.models.vlm_captioner",
        "edgechef.pipeline.caption_buffer",
        "edgechef.pipeline.prompt_builder",
        "edgechef.utils.ring_buffer",
    ):
        if name not in sys.modules:
            sys.modules[name] = ModuleType(name)


_ensure_pipeline_stub()


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


def _make_pipeline_stub() -> MagicMock:
    """create a minimal pipeline stub sufficient for the UI."""
    stub = MagicMock()
    stub.state = _PipelineState(
        latest_caption="onions browning in pan",
        latest_guidance="Stir the onions now.",
        caption_latency_ms=120.5,
        llm_latency_ms=450.0,
        frame_count=42,
        is_running=True,
        last_updated=time.time(),
    )
    stub._guidance_callbacks = []
    stub._caption_callbacks = []
    stub._prompt_builder = MagicMock()
    stub._prompt_builder.recipe_state.return_value = {}
    stub.add_guidance_callback = lambda cb: stub._guidance_callbacks.append(cb)
    stub.add_caption_callback = lambda cb: stub._caption_callbacks.append(cb)
    return stub


@pytest.fixture
def pipeline_stub() -> MagicMock:
    return _make_pipeline_stub()


@pytest.fixture
def client(pipeline_stub: MagicMock) -> TestClient:
    from edgechef.ui.app import create_app

    app = create_app(pipeline=pipeline_stub, tts=NullTTS())
    return TestClient(app)


# ---------------------------------------------------------------------------
# index page
# ---------------------------------------------------------------------------


class TestIndexPage:
    def test_index_returns_html(self, client: TestClient) -> None:
        resp = client.get("/")
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]

    def test_index_contains_edgechef_title(self, client: TestClient) -> None:
        resp = client.get("/")
        assert "EdgeChef" in resp.text

    def test_index_contains_guidance_div(self, client: TestClient) -> None:
        resp = client.get("/")
        assert 'id="guidance-text"' in resp.text

    def test_index_contains_alert_banner(self, client: TestClient) -> None:
        resp = client.get("/")
        assert 'id="alert-banner"' in resp.text

    def test_index_contains_mute_button(self, client: TestClient) -> None:
        resp = client.get("/")
        assert 'id="mute-btn"' in resp.text

    def test_index_contains_camera_section(self, client: TestClient) -> None:
        resp = client.get("/")
        assert 'id="camera-container"' in resp.text


# ---------------------------------------------------------------------------
# api/state
# ---------------------------------------------------------------------------


class TestApiState:
    def test_state_returns_json(self, client: TestClient) -> None:
        resp = client.get("/api/state")
        assert resp.status_code == 200
        data = resp.json()
        assert "latest_caption" in data
        assert "latest_guidance" in data

    def test_state_values_from_pipeline(self, client: TestClient) -> None:
        data = client.get("/api/state").json()
        assert data["latest_caption"] == "onions browning in pan"
        assert data["latest_guidance"] == "Stir the onions now."
        assert data["frame_count"] == 42
        assert data["is_running"] is True

    def test_state_includes_mute_status(self, client: TestClient) -> None:
        data = client.get("/api/state").json()
        assert "is_muted" in data
        assert data["is_muted"] is False


# ---------------------------------------------------------------------------
# api/mute
# ---------------------------------------------------------------------------


class TestApiMute:
    def test_toggle_mute_returns_muted(self, client: TestClient) -> None:
        resp = client.post("/api/mute")
        assert resp.status_code == 200
        data = resp.json()
        assert data["muted"] is True

    def test_toggle_mute_twice_unmutes(self, client: TestClient) -> None:
        client.post("/api/mute")
        resp = client.post("/api/mute")
        assert resp.json()["muted"] is False


# ---------------------------------------------------------------------------
# api/advance-step
# ---------------------------------------------------------------------------


class TestApiAdvanceStep:
    def test_advance_step_succeeds(
        self,
        client: TestClient,
        pipeline_stub: MagicMock,
    ) -> None:
        resp = client.post("/api/advance-step")
        assert resp.status_code == 200
        assert resp.json() == {"ok": True}
        pipeline_stub._prompt_builder.advance_step.assert_called_once()


# ---------------------------------------------------------------------------
# api/health
# ---------------------------------------------------------------------------


class TestApiHealth:
    def test_health_ok(self, client: TestClient) -> None:
        resp = client.get("/api/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert "timestamp" in data


# ---------------------------------------------------------------------------
# static assets
# ---------------------------------------------------------------------------


class TestStaticAssets:
    def test_css_served(self, client: TestClient) -> None:
        resp = client.get("/static/css/style.css")
        assert resp.status_code == 200
        assert "text/css" in resp.headers["content-type"]

    def test_js_served(self, client: TestClient) -> None:
        resp = client.get("/static/js/main.js")
        assert resp.status_code == 200
        assert "javascript" in resp.headers["content-type"]


# ---------------------------------------------------------------------------
# app creation
# ---------------------------------------------------------------------------


class TestAppCreation:
    def test_create_app_without_tts(self) -> None:
        from edgechef.ui.app import create_app

        stub = _make_pipeline_stub()
        app = create_app(pipeline=stub)
        assert app.title == "EdgeChef"

    def test_create_app_with_null_tts(self) -> None:
        from edgechef.ui.app import create_app

        stub = _make_pipeline_stub()
        app = create_app(pipeline=stub, tts=NullTTS())
        assert app.title == "EdgeChef"
