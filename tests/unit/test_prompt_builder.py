"""unit tests for prompt builder."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from edgechef.pipeline.caption_buffer import Caption, CaptionBuffer
from edgechef.pipeline.prompt_builder import PromptBuilder
from edgechef.utils.ring_buffer import TimestampedItem

# path to real prompt templates (relative to repo root)
PROMPTS_DIR = Path(__file__).parent.parent.parent / "configs" / "prompts"
RECIPES_DIR = Path(__file__).parent.parent.parent / "configs" / "recipes"


@pytest.fixture
def builder() -> PromptBuilder:
    return PromptBuilder(prompts_dir=PROMPTS_DIR, recipes_dir=RECIPES_DIR)


@pytest.fixture
def simple_recipe() -> dict:
    return {
        "name": "Test Pasta",
        "steps": [
            {"number": 1, "instruction": "boil water"},
            {"number": 2, "instruction": "add pasta"},
            {"number": 3, "instruction": "drain and serve"},
        ],
    }


@pytest.fixture
def buffer_with_captions() -> CaptionBuffer:
    buf = CaptionBuffer(capacity=10, compaction_trigger=9, compaction_size=3)
    t = time.time()
    buf.add("cutting board with onions", timestamp=t - 10, frame_index=0)
    buf.add("pan heating on stove", timestamp=t - 5, frame_index=1)
    buf.add("oil shimmering in pan", timestamp=t, frame_index=2)
    return buf


class TestPromptBuilder:
    def test_build_system_prompt_not_empty(self, builder: PromptBuilder) -> None:
        prompt = builder.build_system_prompt()
        assert len(prompt) > 0
        assert "cooking" in prompt.lower() or "chef" in prompt.lower()

    def test_build_user_message_no_recipe(
        self, builder: PromptBuilder, buffer_with_captions: CaptionBuffer
    ) -> None:
        msg = builder.build_user_message(buffer_with_captions)
        assert isinstance(msg, str)
        assert len(msg) > 0

    def test_build_user_message_includes_latest_caption(
        self, builder: PromptBuilder, simple_recipe: dict, buffer_with_captions: CaptionBuffer
    ) -> None:
        builder.set_recipe(simple_recipe)
        msg = builder.build_user_message(buffer_with_captions)
        assert "oil shimmering in pan" in msg

    def test_build_user_message_includes_recipe_name(
        self, builder: PromptBuilder, simple_recipe: dict, buffer_with_captions: CaptionBuffer
    ) -> None:
        builder.set_recipe(simple_recipe)
        msg = builder.build_user_message(buffer_with_captions)
        assert "Test Pasta" in msg

    def test_build_user_message_includes_step(
        self, builder: PromptBuilder, simple_recipe: dict, buffer_with_captions: CaptionBuffer
    ) -> None:
        builder.set_recipe(simple_recipe)
        msg = builder.build_user_message(buffer_with_captions)
        assert "boil water" in msg

    def test_advance_step(
        self, builder: PromptBuilder, simple_recipe: dict, buffer_with_captions: CaptionBuffer
    ) -> None:
        builder.set_recipe(simple_recipe)
        builder.advance_step()
        msg = builder.build_user_message(buffer_with_captions)
        assert "add pasta" in msg

    def test_advance_step_does_not_exceed_max(
        self, builder: PromptBuilder, simple_recipe: dict, buffer_with_captions: CaptionBuffer
    ) -> None:
        builder.set_recipe(simple_recipe)
        for _ in range(10):
            builder.advance_step()
        msg = builder.build_user_message(buffer_with_captions)
        assert "drain and serve" in msg

    def test_build_compaction_prompt(self, builder: PromptBuilder) -> None:
        items = [
            TimestampedItem(
                timestamp=1.0, data=Caption(text="onions in pan", timestamp=1.0, frame_index=0)
            ),
            TimestampedItem(
                timestamp=2.0, data=Caption(text="oil shimmering", timestamp=2.0, frame_index=1)
            ),
        ]
        prompt = builder.build_compaction_prompt(items)
        assert "onions in pan" in prompt
        assert "oil shimmering" in prompt

    def test_load_pasta_marinara_recipe(
        self, builder: PromptBuilder, buffer_with_captions: CaptionBuffer
    ) -> None:
        builder.load_recipe("pasta_marinara")
        msg = builder.build_user_message(buffer_with_captions)
        assert "Pasta Marinara" in msg or "pasta" in msg.lower()

    def test_empty_buffer_message(self, builder: PromptBuilder, simple_recipe: dict) -> None:
        builder.set_recipe(simple_recipe)
        empty_buffer = CaptionBuffer()
        msg = builder.build_user_message(empty_buffer)
        assert isinstance(msg, str)
