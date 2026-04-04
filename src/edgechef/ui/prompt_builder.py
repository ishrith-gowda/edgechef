"""LLM prompt builder for cooking assistant."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

# Type stub for caption buffer (will be implemented by Vincent)
try:
    from edgechef.pipeline.caption_buffer import CaptionBuffer, TimestampedCaption
except ImportError:
    # Fallback for development before pipeline module exists
    from dataclasses import dataclass as TimestampedCaption  # type: ignore
    CaptionBuffer = Any  # type: ignore


@dataclass
class Recipe:
    """Recipe structure for prompt context."""

    name: str
    ingredients: list[str]
    steps: list[str]
    current_step: int = 0

    @property
    def current_step_description(self) -> str:
        """Get current step description."""
        if 0 <= self.current_step < len(self.steps):
            return self.steps[self.current_step]
        return "Recipe complete"

    @property
    def total_steps(self) -> int:
        """Total number of steps."""
        return len(self.steps)


class PromptBuilder:
    """Builds LLM prompts for the cooking assistant.
    
    Combines system prompts, recipe context, and visual observations
    into a complete prompt for the LLM.
    """

    def __init__(
        self,
        system_prompt_path: Path | str | None = None,
        user_prompt_template_path: Path | str | None = None,
    ) -> None:
        """Initialize prompt builder.
        
        Args:
            system_prompt_path: Path to system prompt file. 
                Defaults to configs/prompts/system_prompt.txt
            user_prompt_template_path: Path to user prompt template file.
                Defaults to configs/prompts/user_prompt_template.txt
        """
        # Set default paths relative to project root
        if system_prompt_path is None:
            system_prompt_path = Path("configs/prompts/system_prompt.txt")
        if user_prompt_template_path is None:
            user_prompt_template_path = Path("configs/prompts/user_prompt_template.txt")

        self.system_prompt_path = Path(system_prompt_path)
        self.user_prompt_template_path = Path(user_prompt_template_path)

        # Load prompts
        self.system_prompt = self._load_system_prompt()
        self.user_prompt_template = self._load_user_prompt_template()

    def _load_system_prompt(self) -> str:
        """Load system prompt from file."""
        if not self.system_prompt_path.exists():
            raise FileNotFoundError(
                f"System prompt not found: {self.system_prompt_path}"
            )
        return self.system_prompt_path.read_text().strip()

    def _load_user_prompt_template(self) -> str:
        """Load user prompt template from file."""
        if not self.user_prompt_template_path.exists():
            raise FileNotFoundError(
                f"User prompt template not found: {self.user_prompt_template_path}"
            )
        return self.user_prompt_template_path.read_text().strip()

    def build_prompt(
        self,
        recipe: Recipe,
        caption_buffer: CaptionBuffer | None = None,
        latest_caption: str | None = None,
        latest_timestamp: datetime | None = None,
    ) -> dict[str, str]:
        """Build complete prompt for LLM.
        
        Args:
            recipe: Current recipe being followed
            caption_buffer: Buffer of recent visual captions (from Vincent's pipeline)
            latest_caption: Most recent caption from VLM
            latest_timestamp: Timestamp of latest caption
            
        Returns:
            Dictionary with 'system' and 'user' keys containing prompt text
        """
        # Format ingredients
        ingredients_list = "\n".join(
            f"- {ingredient}" for ingredient in recipe.ingredients
        )

        # Format recipe steps
        recipe_steps = "\n".join(
            f"{i + 1}. {step}" for i, step in enumerate(recipe.steps)
        )

        # Format observation history from caption buffer
        observation_history = self._format_observations(caption_buffer)

        # Format latest observation
        if latest_caption and latest_timestamp:
            latest_time_str = latest_timestamp.strftime("%H:%M:%S")
            latest_obs = latest_caption
        else:
            latest_time_str = datetime.now().strftime("%H:%M:%S")
            latest_obs = "No observation yet"

        # Build user prompt from template
        user_prompt = self.user_prompt_template.format(
            recipe_name=recipe.name,
            ingredients_list=ingredients_list,
            recipe_steps=recipe_steps,
            current_step_number=recipe.current_step + 1,
            total_steps=recipe.total_steps,
            current_step_description=recipe.current_step_description,
            observation_history=observation_history,
            latest_timestamp=latest_time_str,
            latest_caption=latest_obs,
        )

        return {
            "system": self.system_prompt,
            "user": user_prompt,
        }

    def _format_observations(
        self, caption_buffer: CaptionBuffer | None
    ) -> str:
        """Format observation history from caption buffer.
        
        Args:
            caption_buffer: Buffer containing timestamped captions
            
        Returns:
            Formatted string of observations
        """
        if caption_buffer is None:
            return "(No observations yet - camera initializing)"

        try:
            # Get captions from buffer (Vincent's implementation)
            captions = caption_buffer.get_all()
            
            if not captions:
                return "(No observations yet - camera initializing)"

            # Format each caption with timestamp
            lines = []
            for caption in captions[-10:]:  # Last 10 observations
                timestamp_str = caption.timestamp.strftime("%H:%M:%S")
                marker = "[SUMMARY]" if caption.is_summary else ""
                lines.append(f"[{timestamp_str}] {marker} {caption.caption}".strip())

            return "\n".join(lines)

        except AttributeError:
            # Fallback if caption_buffer doesn't have expected interface yet
            return "(Caption buffer interface pending)"

    def reload_prompts(self) -> None:
        """Reload prompts from disk.
        
        Useful for testing prompt changes without restarting the system.
        """
        self.system_prompt = self._load_system_prompt()
        self.user_prompt_template = self._load_user_prompt_template()

    def get_safety_alert_prompt(self, hazard_type: str, caption: str) -> str:
        """Generate urgent safety alert prompt.
        
        Args:
            hazard_type: Type of hazard detected (smoke, flame, boilover, etc.)
            caption: VLM caption describing the hazard
            
        Returns:
            Safety alert text for immediate TTS output
        """
        alerts = {
            "smoke": "⚠️ SAFETY ALERT: I see smoke. Turn off the burner immediately!",
            "flame": "⚠️ SAFETY ALERT: I see flames. Turn off heat and use lid to smother if safe!",
            "boilover": "⚠️ SAFETY ALERT: Pot is boiling over. Reduce heat and move pot if needed!",
            "empty_pan": "⚠️ SAFETY ALERT: Empty pan on hot burner. Turn it off now to prevent damage!",
        }
        
        return alerts.get(
            hazard_type.lower(),
            f"⚠️ SAFETY ALERT: {hazard_type} detected. Check your cooking area!",
        )
