"""unit tests for the hazard detector and pipeline alert integration."""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from types import ModuleType
from unittest.mock import MagicMock

import pytest

from edgechef.safety.detector import (
    BaseHazardDetector,
    DetectionResult,
    HazardClass,
    MockHazardDetector,
)


# ---------------------------------------------------------------------------
# MockHazardDetector
# ---------------------------------------------------------------------------


class TestMockHazardDetector:
    def test_returns_none_when_sequence_empty(self) -> None:
        det = MockHazardDetector(sequence=[])
        assert det.detect(None) is None

    def test_returns_detection_from_sequence(self) -> None:
        det = MockHazardDetector(
            sequence=[(HazardClass.SMOKE, 0.95)],
            confidence_threshold=0.8,
        )
        result = det.detect(None)
        assert result is not None
        assert result.hazard == HazardClass.SMOKE
        assert abs(result.confidence - 0.95) < 1e-9

    def test_returns_none_for_none_entry(self) -> None:
        det = MockHazardDetector(sequence=[None, (HazardClass.FIRE, 0.9)])
        assert det.detect(None) is None
        result = det.detect(None)
        assert result is not None
        assert result.hazard == HazardClass.FIRE

    def test_cycles_sequence(self) -> None:
        det = MockHazardDetector(sequence=[(HazardClass.BOILOVER, 0.85)])
        for _ in range(5):
            result = det.detect(None)
            assert result is not None
            assert result.hazard == HazardClass.BOILOVER

    def test_suppresses_below_threshold(self) -> None:
        det = MockHazardDetector(
            sequence=[(HazardClass.SMOKE, 0.5)],
            confidence_threshold=0.8,
        )
        assert det.detect(None) is None

    def test_result_has_timestamp(self) -> None:
        det = MockHazardDetector(sequence=[(HazardClass.EMPTY_PAN, 0.9)])
        before = time.time()
        result = det.detect(None)
        after = time.time()
        assert result is not None
        assert before <= result.timestamp <= after

    def test_all_hazard_classes(self) -> None:
        for hazard in HazardClass:
            det = MockHazardDetector(sequence=[(hazard, 0.9)])
            result = det.detect(None)
            assert result is not None
            assert result.hazard == hazard


# ---------------------------------------------------------------------------
# DetectionResult
# ---------------------------------------------------------------------------


class TestDetectionResult:
    def test_fields(self) -> None:
        ts = time.time()
        r = DetectionResult(hazard=HazardClass.FIRE, confidence=0.99, timestamp=ts)
        assert r.hazard == HazardClass.FIRE
        assert r.confidence == 0.99
        assert r.timestamp == ts


# ---------------------------------------------------------------------------
# Pipeline alert integration (debounce + callbacks)
# ---------------------------------------------------------------------------


def _make_pipeline_with_detector(
    detector: BaseHazardDetector,
    debounce_s: float = 0.0,
) -> object:
    """create a minimal CookingPipeline stub that exercises alert logic only."""
    # stub heavy imports so we can import cooking_pipeline in test
    for name in (
        "cv2",
        "numpy",
        "np",
        "edgechef.capture.frame_sampler",
    ):
        sys.modules.setdefault(name, ModuleType(name))

    from edgechef.pipeline.cooking_pipeline import CookingPipeline, PipelineConfig

    config = PipelineConfig(alert_debounce_s=debounce_s)
    pipeline = CookingPipeline.__new__(CookingPipeline)
    pipeline._config = config
    pipeline._detector = detector
    pipeline._alert_callbacks = []
    pipeline._last_alert_time = {}
    pipeline.state = MagicMock()
    pipeline.state.latest_alert = None
    return pipeline


def _ensure_pipeline_importable() -> None:
    """stub cooking_pipeline's heavy deps so the real module can be imported."""
    for name in (
        "cv2",
        "numpy",
        "edgechef.capture",
        "edgechef.capture.frame_sampler",
        "edgechef.models.vlm_captioner",
        "edgechef.models.llm_reasoner",
        "edgechef.pipeline.caption_buffer",
        "edgechef.pipeline.prompt_builder",
        "edgechef.utils.ring_buffer",
    ):
        if name not in sys.modules:
            sys.modules[name] = ModuleType(name)

    # provide the specific names cooking_pipeline imports from each stub
    frame_sampler_mod = sys.modules["edgechef.capture.frame_sampler"]
    for attr in ("CapturedFrame", "FrameSampler", "FrameSamplerConfig"):
        if not hasattr(frame_sampler_mod, attr):
            setattr(frame_sampler_mod, attr, MagicMock)

    vlm_mod = sys.modules["edgechef.models.vlm_captioner"]
    for attr in ("BaseCaptioner", "CaptionResult"):
        if not hasattr(vlm_mod, attr):
            setattr(vlm_mod, attr, MagicMock)

    llm_mod = sys.modules["edgechef.models.llm_reasoner"]
    for attr in ("BaseLLMReasoner", "ReasoningResult"):
        if not hasattr(llm_mod, attr):
            setattr(llm_mod, attr, MagicMock)

    buf_mod = sys.modules["edgechef.pipeline.caption_buffer"]
    for attr in ("Caption", "CaptionBuffer"):
        if not hasattr(buf_mod, attr):
            setattr(buf_mod, attr, MagicMock)

    pb_mod = sys.modules["edgechef.pipeline.prompt_builder"]
    if not hasattr(pb_mod, "PromptBuilder"):
        pb_mod.PromptBuilder = MagicMock  # type: ignore[attr-defined]


_ensure_pipeline_importable()


class TestPipelineDebounce:
    def test_alert_allowed_first_time(self) -> None:
        from edgechef.pipeline.cooking_pipeline import CookingPipeline, PipelineConfig

        pipeline = CookingPipeline.__new__(CookingPipeline)
        pipeline._config = PipelineConfig(alert_debounce_s=3.0)
        pipeline._last_alert_time = {}
        result = DetectionResult(HazardClass.SMOKE, 0.9, time.time())
        assert pipeline._is_alert_allowed(result) is True

    def test_alert_suppressed_within_debounce(self) -> None:
        from edgechef.pipeline.cooking_pipeline import CookingPipeline, PipelineConfig

        pipeline = CookingPipeline.__new__(CookingPipeline)
        pipeline._config = PipelineConfig(alert_debounce_s=10.0)
        pipeline._last_alert_time = {"smoke": time.time()}
        result = DetectionResult(HazardClass.SMOKE, 0.9, time.time())
        assert pipeline._is_alert_allowed(result) is False

    def test_alert_allowed_after_debounce_expires(self) -> None:
        from edgechef.pipeline.cooking_pipeline import CookingPipeline, PipelineConfig

        pipeline = CookingPipeline.__new__(CookingPipeline)
        pipeline._config = PipelineConfig(alert_debounce_s=0.01)
        pipeline._last_alert_time = {"smoke": time.time() - 1.0}
        result = DetectionResult(HazardClass.SMOKE, 0.9, time.time())
        assert pipeline._is_alert_allowed(result) is True

    def test_different_classes_debounced_independently(self) -> None:
        from edgechef.pipeline.cooking_pipeline import CookingPipeline, PipelineConfig

        pipeline = CookingPipeline.__new__(CookingPipeline)
        pipeline._config = PipelineConfig(alert_debounce_s=10.0)
        pipeline._last_alert_time = {"smoke": time.time()}

        smoke = DetectionResult(HazardClass.SMOKE, 0.9, time.time())
        fire = DetectionResult(HazardClass.FIRE, 0.9, time.time())

        assert pipeline._is_alert_allowed(smoke) is False
        assert pipeline._is_alert_allowed(fire) is True

    def test_add_alert_callback(self) -> None:
        from edgechef.pipeline.cooking_pipeline import CookingPipeline

        pipeline = CookingPipeline.__new__(CookingPipeline)
        pipeline._alert_callbacks = []
        cb = MagicMock()
        pipeline.add_alert_callback(cb)
        assert cb in pipeline._alert_callbacks


# ---------------------------------------------------------------------------
# UI alert route
# ---------------------------------------------------------------------------


def _ensure_ui_stubs() -> None:
    # stub heavy transitive deps so edgechef.ui.app can be imported without
    # cv2 / numpy / the real pipeline module.
    # NOTE: do NOT stub edgechef.pipeline.cooking_pipeline here — the debounce
    # tests in this file need the real module. The UI routes only reference it
    # under TYPE_CHECKING so it is never imported at runtime.
    for name in (
        "edgechef.pipeline.caption_buffer",
        "edgechef.pipeline.prompt_builder",
        "edgechef.capture",
        "edgechef.capture.frame_sampler",
        "edgechef.models.llm_reasoner",
        "edgechef.models.vlm_captioner",
        "edgechef.utils.ring_buffer",
    ):
        if name not in sys.modules:
            sys.modules[name] = ModuleType(name)


_ensure_ui_stubs()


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


def _make_pipeline_stub() -> MagicMock:
    stub = MagicMock()
    stub.state = _PipelineState()
    stub._guidance_callbacks = []
    stub._caption_callbacks = []
    stub._alert_callbacks = []
    stub._prompt_builder = MagicMock()
    stub.add_guidance_callback = lambda cb: stub._guidance_callbacks.append(cb)
    stub.add_caption_callback = lambda cb: stub._caption_callbacks.append(cb)
    stub.add_alert_callback = lambda cb: stub._alert_callbacks.append(cb)
    return stub


class TestAlertRoute:
    @pytest.fixture
    def client(self) -> object:
        from fastapi.testclient import TestClient

        from edgechef.audio.tts import NullTTS
        from edgechef.ui.app import create_app

        stub = _make_pipeline_stub()
        app = create_app(pipeline=stub, tts=NullTTS())
        return TestClient(app)

    def test_state_includes_latest_alert_null(self, client: object) -> None:
        resp = client.get("/api/state")
        assert resp.status_code == 200
        assert resp.json()["latest_alert"] is None

    def test_state_includes_latest_alert_when_set(self, client: object) -> None:
        from fastapi.testclient import TestClient

        from edgechef.audio.tts import NullTTS
        from edgechef.ui.app import create_app

        stub = _make_pipeline_stub()
        stub.state.latest_alert = DetectionResult(
            hazard=HazardClass.SMOKE, confidence=0.92, timestamp=1234567890.0
        )
        app = create_app(pipeline=stub, tts=NullTTS())
        c = TestClient(app)
        data = c.get("/api/state").json()
        assert data["latest_alert"] is not None
        assert data["latest_alert"]["type"] == "smoke"
        assert abs(data["latest_alert"]["confidence"] - 0.92) < 1e-9
        assert "message" in data["latest_alert"]

    def test_alert_callback_registered_on_pipeline(self) -> None:
        from edgechef.audio.tts import NullTTS
        from edgechef.ui.app import create_app

        stub = _make_pipeline_stub()
        create_app(pipeline=stub, tts=NullTTS())
        assert len(stub._alert_callbacks) == 1
