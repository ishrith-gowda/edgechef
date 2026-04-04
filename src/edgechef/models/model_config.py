"""model configuration: loads VLM and LLM settings from configs/settings.yaml."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "settings.yaml"
DEFAULT_VLM_COMMAND = [
    "python3",
    "-m",
    "nano_llm.infer",
    "--image",
    "{input_image}",
    "--output",
    "{output_json}",
]
DEFAULT_LLM_COMMAND = [
    "python3",
    "-m",
    "tensorrt_llm.inference",
    "--prompt",
    "{prompt}",
    "--output",
    "{output_json}",
]


@dataclass
class VLMConfig:
    """configuration for the VLM container."""

    name: str
    container: str
    container_command: list[str] = field(default_factory=list)
    max_tokens: int = 100


@dataclass
class LLMConfig:
    """configuration for the LLM container."""

    name: str
    container: str
    container_command: list[str] = field(default_factory=list)
    max_tokens: int = 150
    temperature: float = 0.7


def _normalize_command(command: Any) -> list[str]:  # noqa: ANN401
    """coerce a command specification to a list of strings."""
    if isinstance(command, str):
        return command.split()
    if isinstance(command, list):
        return [str(item) for item in command]
    msg = "container_command must be a string or a list of strings"
    raise TypeError(msg)


def load_model_config(config_path: Path | str = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """load VLM and LLM configuration from a YAML settings file.

    args:
        config_path: path to the settings YAML file

    returns:
        dict with ``vlm`` and ``llm`` keys mapping to config dataclasses
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Model config not found: {path}")

    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    models = config.get("models", {})
    vlm = models.get("vlm", {})
    llm = models.get("llm", {})

    vlm_command = _normalize_command(vlm.get("container_command", DEFAULT_VLM_COMMAND))
    llm_command = _normalize_command(llm.get("container_command", DEFAULT_LLM_COMMAND))

    return {
        "vlm": VLMConfig(
            name=vlm.get("name", "nanovlm"),
            container=vlm.get("container", "dustynv/nano_llm:r36.2.0"),
            container_command=vlm_command,
            max_tokens=vlm.get("max_tokens", 100),
        ),
        "llm": LLMConfig(
            name=llm.get("name", "llama-3.2-3b-int4"),
            container=llm.get("container", "nvcr.io/nvidia/tensorrt-llm:latest"),
            container_command=llm_command,
            max_tokens=llm.get("max_tokens", 150),
            temperature=llm.get("temperature", 0.7),
        ),
    }
