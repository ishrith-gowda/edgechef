"""Unit tests for prompt builder."""

from datetime import datetime
import pytest
from edgechef.ui.prompt_builder import PromptBuilder, Recipe


def test_prompt_builder_loads():
    """Test prompt builder loads templates."""
    builder = PromptBuilder()
    assert "EdgeChef" in builder.system_prompt
    assert "{recipe_name}" in builder.user_prompt_template


def test_build_prompt_basic():
    """Test building basic prompt."""
    builder = PromptBuilder()
    recipe = Recipe(
        name="Test Recipe",
        ingredients=["eggs"],
        steps=["cook eggs"],
        current_step=0,
    )
    
    result = builder.build_prompt(
        recipe=recipe,
        latest_caption="cooking eggs",
        latest_timestamp=datetime(2026, 4, 4, 10, 0, 0),
    )
    
    assert "system" in result
    assert "user" in result
    assert "Test Recipe" in result["user"]
