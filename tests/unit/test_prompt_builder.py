"""unit tests for prompt builder."""

import pytest

from edgechef.pipeline.prompt_builder import PromptBuilder


def test_prompt_builder_loads():
    """prompt builder loads templates without error."""
    builder = PromptBuilder()
    assert "EdgeChef" in builder.build_system_prompt()


def test_build_prompt_basic(sample_recipe):
    """build_user_message returns a string containing the recipe name."""
    from unittest.mock import MagicMock

    builder = PromptBuilder()
    builder.set_recipe(sample_recipe)

    buffer = MagicMock()
    buffer.get_all.return_value = []

    result = builder.build_user_message(buffer)
    assert "test pasta" in result


def test_recipe_state_empty():
    """recipe_state returns empty dict when no recipe loaded."""
    builder = PromptBuilder()
    assert builder.recipe_state() == {}


def test_recipe_state_with_recipe(sample_recipe):
    """recipe_state returns correct fields after loading a recipe."""
    builder = PromptBuilder()
    builder.set_recipe(sample_recipe)
    state = builder.recipe_state()
    assert state["name"] == "test pasta"
    assert state["current_step"] == 1
    assert state["total_steps"] == 3
    assert "boil" in state["current_step_description"]


def test_advance_step(sample_recipe):
    """advance_step increments current step."""
    builder = PromptBuilder()
    builder.set_recipe(sample_recipe)
    builder.advance_step()
    assert builder.recipe_state()["current_step"] == 2


def test_advance_step_clamps_at_max(sample_recipe):
    """advance_step does not exceed total steps."""
    builder = PromptBuilder()
    builder.set_recipe(sample_recipe)
    for _ in range(10):
        builder.advance_step()
    assert builder.recipe_state()["current_step"] == 3
