"""integration tests for the end-to-end pipeline using mock components."""

from __future__ import annotations

import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from edgechef.capture.frame_sampler import CapturedFrame, FrameSampler, FrameSamplerConfig
from edgechef.models.llm_reasoner import MockLLMReasoner
from edgechef.models.vlm_captioner import MockCaptioner
from edgechef.pipeline.cooking_pipeline import CookingPipeline, PipelineConfig


PROMPTS_DIR = str(Path(__file__).parent.parent.parent / "configs" / "prompts")
RECIPES_DIR = str(Path(__file__).parent.parent.parent / "configs" / "recipes")


def _make_mock_sampler(num_frames: int = 5) -> FrameSampler:
    """build a FrameSampler that yields num_frames synthetic frames then stops."""
    frames = [
        CapturedFrame(
            frame=np.zeros((480, 640, 3), dtype=np.uint8),
            timestamp=time.time() + i * 0.1,
            frame_index=i,
        )
        for i in range(num_frames)
    ]

    config = FrameSamplerConfig(fps=20.0)
    sampler = FrameSampler(config)

    # override start/stop to avoid real camera
    sampler.start = MagicMock()
    sampler.stop = MagicMock()

    frame_iter = iter(frames)

    def fake_get_frame(timeout: float = 2.0) -> CapturedFrame | None:
        try:
            return next(frame_iter)
        except StopIteration:
            time.sleep(timeout)
            return None

    sampler.get_frame = fake_get_frame
    return sampler


class TestCookingPipelineIntegration:
    def test_pipeline_produces_captions(self) -> None:
        """pipeline should populate state.latest_caption after frames are processed."""
        config = PipelineConfig(
            prompts_dir=PROMPTS_DIR,
            recipes_dir=RECIPES_DIR,
            recipe_id="pasta_marinara",
            reasoning_interval=0.2,
        )
        sampler = _make_mock_sampler(num_frames=3)
        captioner = MockCaptioner(latency_ms=10.0)
        reasoner = MockLLMReasoner(latency_ms=20.0)

        pipeline = CookingPipeline(
            config=config,
            captioner=captioner,
            reasoner=reasoner,
            sampler=sampler,
        )

        pipeline.start()
        time.sleep(1.5)
        pipeline.stop()

        assert pipeline.state.frame_count > 0
        assert pipeline.state.latest_caption != ""

    def test_pipeline_produces_guidance(self) -> None:
        """pipeline should call LLM and populate state.latest_guidance."""
        config = PipelineConfig(
            prompts_dir=PROMPTS_DIR,
            recipes_dir=RECIPES_DIR,
            reasoning_interval=0.1,
        )
        sampler = _make_mock_sampler(num_frames=5)
        captioner = MockCaptioner(latency_ms=5.0)
        reasoner = MockLLMReasoner(latency_ms=10.0)

        pipeline = CookingPipeline(
            config=config,
            captioner=captioner,
            reasoner=reasoner,
            sampler=sampler,
        )

        pipeline.start()
        time.sleep(1.5)
        pipeline.stop()

        assert pipeline.state.latest_guidance != ""

    def test_guidance_callback_invoked(self) -> None:
        """registered guidance callbacks should be called with each LLM result."""
        config = PipelineConfig(
            prompts_dir=PROMPTS_DIR,
            recipes_dir=RECIPES_DIR,
            reasoning_interval=0.1,
        )
        sampler = _make_mock_sampler(num_frames=5)
        captioner = MockCaptioner(latency_ms=5.0)
        reasoner = MockLLMReasoner(latency_ms=10.0)

        received: list[str] = []
        pipeline = CookingPipeline(
            config=config,
            captioner=captioner,
            reasoner=reasoner,
            sampler=sampler,
        )
        pipeline.add_guidance_callback(lambda r: received.append(r.text))

        pipeline.start()
        time.sleep(1.5)
        pipeline.stop()

        assert len(received) > 0

    def test_pipeline_context_manager(self) -> None:
        """pipeline should stop cleanly when used as a context manager."""
        config = PipelineConfig(
            prompts_dir=PROMPTS_DIR,
            recipes_dir=RECIPES_DIR,
            reasoning_interval=0.5,
        )
        sampler = _make_mock_sampler(num_frames=2)
        captioner = MockCaptioner()
        reasoner = MockLLMReasoner()

        with CookingPipeline(config=config, captioner=captioner, reasoner=reasoner, sampler=sampler) as pipeline:
            assert pipeline.state.is_running
            time.sleep(0.5)

        assert not pipeline.state.is_running

    def test_pipeline_no_recipe(self) -> None:
        """pipeline should work when no recipe is specified."""
        config = PipelineConfig(
            prompts_dir=PROMPTS_DIR,
            recipes_dir=RECIPES_DIR,
            recipe_id=None,
            reasoning_interval=0.2,
        )
        sampler = _make_mock_sampler(num_frames=3)
        pipeline = CookingPipeline(
            config=config,
            captioner=MockCaptioner(),
            reasoner=MockLLMReasoner(),
            sampler=sampler,
        )
        pipeline.start()
        time.sleep(1.0)
        pipeline.stop()
        # should not raise
