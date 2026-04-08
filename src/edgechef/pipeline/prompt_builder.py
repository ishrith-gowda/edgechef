"""prompt builder: assembles LLM prompts from templates, recipe, and caption buffer."""

from __future__ import annotations

import datetime
from pathlib import Path

import yaml

from edgechef.pipeline.caption_buffer import Caption, CaptionBuffer
from edgechef.utils.ring_buffer import TimestampedItem


class PromptBuilder:
    """assembles structured prompts for the LLM from config templates and live context.

    loads prompt templates from the configs/prompts/ directory and recipe data
    from configs/recipes/. can be used standalone or as part of CookingPipeline.

    args:
        prompts_dir: path to the configs/prompts/ directory
        recipes_dir: path to the configs/recipes/ directory
    """

    def __init__(
        self,
        prompts_dir: str | Path = "configs/prompts",
        recipes_dir: str | Path = "configs/recipes",
    ) -> None:
        self._prompts_dir = Path(prompts_dir)
        self._recipes_dir = Path(recipes_dir)

        self._system_template = self._load_text("system_v1.txt")
        self._context_template = self._load_text("context_v1.txt")
        self._compaction_template = self._load_text("compaction_v1.txt")

        self._recipe: dict | None = None
        self._current_step: int = 1

    # ------------------------------------------------------------------
    # recipe management
    # ------------------------------------------------------------------

    def load_recipe(self, recipe_id: str) -> None:
        """load a recipe yaml file by id (filename without extension).

        args:
            recipe_id: e.g. "pasta_marinara" to load pasta_marinara.yaml
        """
        recipe_path = self._recipes_dir / f"{recipe_id}.yaml"
        with recipe_path.open() as f:
            self._recipe = yaml.safe_load(f)
        self._current_step = 1

    def set_recipe(self, recipe: dict) -> None:
        """set recipe data directly (useful in tests).

        args:
            recipe: dict matching the recipe yaml schema
        """
        self._recipe = recipe
        self._current_step = 1

    def advance_step(self) -> None:
        """move to the next recipe step."""
        if self._recipe is None:
            return
        max_step = len(self._recipe.get("steps", []))
        if self._current_step < max_step:
            self._current_step += 1

    def recipe_state(self) -> dict:
        """return current recipe progress for the UI."""
        if self._recipe is None:
            return {}
        steps = self._recipe.get("steps", [])
        return {
            "name": self._recipe.get("name", ""),
            "current_step": self._current_step,
            "total_steps": len(steps),
            "current_step_description": next(
                (s["instruction"] for s in steps if s["number"] == self._current_step), ""
            ),
        }

    # ------------------------------------------------------------------
    # prompt assembly
    # ------------------------------------------------------------------

    def build_system_prompt(self) -> str:
        """return the static system prompt."""
        return self._system_template.strip()

    def build_user_message(self, buffer: CaptionBuffer) -> str:
        """assemble the user message from recipe context and caption buffer.

        args:
            buffer: caption buffer containing rolling observations

        returns:
            formatted user message string
        """
        recipe_name, steps_text, current_step_num, current_step_desc = self._format_recipe()

        all_items = buffer.get_all()
        observations_text, latest_caption, latest_ts = self._format_observations(all_items)

        return self._context_template.format(
            recipe_name=recipe_name,
            recipe_steps_formatted=steps_text,
            current_step_number=current_step_num,
            current_step_description=current_step_desc,
            observations_formatted=observations_text,
            timestamp=latest_ts,
            latest_caption=latest_caption,
        ).strip()

    def build_compaction_prompt(self, items: list[TimestampedItem[Caption]]) -> str:
        """build a prompt for LLM-driven caption compaction.

        args:
            items: list of oldest caption entries to be summarized

        returns:
            formatted compaction prompt
        """
        lines = [f"[{self._fmt_ts(item.timestamp)}] {item.data.text}" for item in items]
        observations_list = "\n".join(lines)
        return self._compaction_template.format(observations_list=observations_list).strip()

    # ------------------------------------------------------------------
    # internal helpers
    # ------------------------------------------------------------------

    def _format_recipe(self) -> tuple[str, str, int, str]:
        """return (recipe_name, steps_text, current_step_num, current_step_desc)."""
        if self._recipe is None:
            return "Unknown Recipe", "No recipe loaded.", 1, "Follow the recipe steps."

        name = self._recipe.get("name", "Unknown Recipe")
        steps = self._recipe.get("steps", [])

        steps_text = "\n".join(f"  {s['number']}. {s['instruction']}" for s in steps)

        current = next(
            (s for s in steps if s["number"] == self._current_step),
            steps[0] if steps else None,
        )
        current_num = current["number"] if current else 1
        current_desc = current["instruction"] if current else "Follow the recipe steps."

        return name, steps_text, current_num, current_desc

    def _format_observations(self, items: list[TimestampedItem[Caption]]) -> tuple[str, str, str]:
        """return (all_observations_text, latest_caption_text, latest_ts_str)."""
        if not items:
            return "(no observations yet)", "(no observations yet)", "??:??:??"

        # all except the last go into the rolling context block
        context_items = items[:-1]
        latest = items[-1]

        obs_lines = [f"[{self._fmt_ts(item.timestamp)}] {item.data.text}" for item in context_items]
        observations_text = "\n".join(obs_lines) if obs_lines else "(no prior observations)"

        return observations_text, latest.data.text, self._fmt_ts(latest.timestamp)

    @staticmethod
    def _fmt_ts(ts: float) -> str:
        """format unix timestamp as HH:MM:SS."""
        return datetime.datetime.fromtimestamp(ts).strftime("%H:%M:%S")

    def _load_text(self, filename: str) -> str:
        """load a text prompt template."""
        return (self._prompts_dir / filename).read_text()
