"""unit tests for the VLM and LLM docker-based wrapper modules."""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path
from types import ModuleType
from unittest import mock

import pytest

# ---------------------------------------------------------------------------
# stub heavy dependencies so tests run without cv2 / numpy installed
# ---------------------------------------------------------------------------


def _ensure_stubs() -> None:
    for name in (
        "edgechef.capture",
        "edgechef.capture.frame_sampler",
        "edgechef.pipeline",
        "edgechef.pipeline.cooking_pipeline",
        "edgechef.pipeline.caption_buffer",
        "edgechef.pipeline.prompt_builder",
        "edgechef.utils.ring_buffer",
    ):
        sys.modules.setdefault(name, ModuleType(name))


_ensure_stubs()

from edgechef.models.llm_wrapper import LLMInferenceError, LLMWrapper  # noqa: E402
from edgechef.models.model_config import (  # noqa: E402
    LLMConfig,
    VLMConfig,
    load_model_config,
)
from edgechef.models.vlm_wrapper import VLMInferenceError, VLMWrapper  # noqa: E402

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _vlm_config(**overrides: object) -> VLMConfig:
    defaults: dict = {
        "name": "nanovlm",
        "container": "dustynv/nano_llm:r36.2.0",
        "container_command": [
            "python3",
            "-m",
            "nano_llm.infer",
            "--image",
            "{input_image}",
            "--output",
            "{output_json}",
        ],
    }
    defaults.update(overrides)
    return VLMConfig(**defaults)


def _llm_config(**overrides: object) -> LLMConfig:
    defaults: dict = {
        "name": "llama-3.2-3b-int4",
        "container": "nvcr.io/nvidia/tensorrt-llm:latest",
        "container_command": [
            "python3",
            "-m",
            "tensorrt_llm.inference",
            "--prompt",
            "{prompt}",
            "--output",
            "{output_json}",
        ],
    }
    defaults.update(overrides)
    return LLMConfig(**defaults)


# ---------------------------------------------------------------------------
# VLMWrapper — docker command construction
# ---------------------------------------------------------------------------


class TestVLMDockerCommand:
    def test_template_substitution(self, tmp_path: Path) -> None:
        wrapper = VLMWrapper(_vlm_config(), work_dir=tmp_path)
        image_path = tmp_path / "test.png"
        image_path.write_text("dummy")
        command = wrapper._build_docker_command(
            image_path, tmp_path / "vlm_output.json", prompt=None
        )

        assert "docker" in command[0]
        assert command[1:5] == ["run", "--rm", "--gpus", "all"]
        assert "dustynv/nano_llm:r36.2.0" in command
        assert any("/workspace/test.png" in part for part in command)
        assert any("/workspace/vlm_output.json" in part for part in command)

    def test_raises_without_container_command(self, tmp_path: Path) -> None:
        wrapper = VLMWrapper(_vlm_config(container_command=[]), work_dir=tmp_path)
        with pytest.raises(VLMInferenceError, match="container_command"):
            wrapper._build_docker_command(tmp_path / "img.png", tmp_path / "out.json", prompt=None)


# ---------------------------------------------------------------------------
# VLMWrapper — image handling
# ---------------------------------------------------------------------------


class TestVLMImageHandling:
    def test_raises_on_missing_image(self, tmp_path: Path) -> None:
        wrapper = VLMWrapper(_vlm_config(), work_dir=tmp_path)
        with pytest.raises(FileNotFoundError):
            wrapper.infer(tmp_path / "missing.png")

    def test_copies_existing_file(self, tmp_path: Path) -> None:
        wrapper = VLMWrapper(_vlm_config(), work_dir=tmp_path)
        src = tmp_path / "photo.jpg"
        src.write_bytes(b"\xff\xd8\xff")
        dest = tmp_path / "dest"
        dest.mkdir()
        out = wrapper._write_image(src, dest)
        assert out.exists()
        assert out.name == "photo.jpg"


# ---------------------------------------------------------------------------
# VLMWrapper — output parsing
# ---------------------------------------------------------------------------


class TestVLMOutputParsing:
    def test_read_caption_json(self, tmp_path: Path) -> None:
        wrapper = VLMWrapper(_vlm_config(), work_dir=tmp_path)
        out = tmp_path / "vlm_output.json"
        out.write_text(json.dumps({"caption": "a real caption"}))
        assert wrapper._read_caption(out) == "a real caption"

    def test_read_caption_plain_text(self, tmp_path: Path) -> None:
        wrapper = VLMWrapper(_vlm_config(), work_dir=tmp_path)
        out = tmp_path / "vlm_output.json"
        out.write_text("just plain text")
        assert wrapper._read_caption(out) == "just plain text"

    def test_read_caption_missing_file(self, tmp_path: Path) -> None:
        wrapper = VLMWrapper(_vlm_config(), work_dir=tmp_path)
        with pytest.raises(VLMInferenceError, match="not written"):
            wrapper._read_caption(tmp_path / "nope.json")

    def test_read_caption_empty_file(self, tmp_path: Path) -> None:
        wrapper = VLMWrapper(_vlm_config(), work_dir=tmp_path)
        out = tmp_path / "vlm_output.json"
        out.write_text("")
        with pytest.raises(VLMInferenceError, match="empty"):
            wrapper._read_caption(out)


# ---------------------------------------------------------------------------
# VLMWrapper — container integration (mocked)
# ---------------------------------------------------------------------------


class TestVLMInference:
    @mock.patch("edgechef.models.vlm_wrapper.VLMWrapper._run_container")
    def test_infer_file_path(self, mock_run: mock.MagicMock, tmp_path: Path) -> None:
        def fake_run(command: list[str]) -> None:
            vol_mount = command[6]
            host_dir = vol_mount.split(":")[0]
            out = Path(host_dir) / "vlm_output.json"
            out.write_text(json.dumps({"caption": "eggs frying"}))

        mock_run.side_effect = fake_run

        wrapper = VLMWrapper(_vlm_config(), work_dir=tmp_path)
        img = tmp_path / "frame.png"
        img.write_bytes(b"\x89PNG")

        assert wrapper.infer(img) == "eggs frying"
        mock_run.assert_called_once()


# ---------------------------------------------------------------------------
# LLMWrapper — docker command construction
# ---------------------------------------------------------------------------


class TestLLMDockerCommand:
    def test_template_substitution(self, tmp_path: Path) -> None:
        wrapper = LLMWrapper(_llm_config(), work_dir=tmp_path)
        command = wrapper._build_docker_command("hello world", None, tmp_path / "llm_output.json")

        assert "docker" in command[0]
        assert command[1:5] == ["run", "--rm", "--gpus", "all"]
        assert "nvcr.io/nvidia/tensorrt-llm:latest" in command
        assert any("hello world" in part for part in command)
        assert any("/workspace/llm_output.json" in part for part in command)

    def test_context_appended_to_prompt(self, tmp_path: Path) -> None:
        wrapper = LLMWrapper(_llm_config(), work_dir=tmp_path)
        command = wrapper._build_docker_command("prompt", "extra context", tmp_path / "out.json")
        combined = [p for p in command if "prompt" in p and "extra context" in p]
        assert combined, "prompt and context should appear together"

    def test_raises_without_container_command(self, tmp_path: Path) -> None:
        wrapper = LLMWrapper(_llm_config(container_command=[]), work_dir=tmp_path)
        with pytest.raises(LLMInferenceError, match="container_command"):
            wrapper._build_docker_command("hi", None, tmp_path / "out.json")


# ---------------------------------------------------------------------------
# LLMWrapper — output parsing
# ---------------------------------------------------------------------------


class TestLLMOutputParsing:
    def test_read_response_json(self, tmp_path: Path) -> None:
        wrapper = LLMWrapper(_llm_config(), work_dir=tmp_path)
        out = tmp_path / "llm_output.json"
        out.write_text(json.dumps({"text": "stir the sauce"}))
        assert wrapper._read_response(out) == "stir the sauce"

    def test_read_response_plain_text(self, tmp_path: Path) -> None:
        wrapper = LLMWrapper(_llm_config(), work_dir=tmp_path)
        out = tmp_path / "llm_output.json"
        out.write_text("a real llm response")
        assert wrapper._read_response(out) == "a real llm response"

    def test_read_response_missing_file(self, tmp_path: Path) -> None:
        wrapper = LLMWrapper(_llm_config(), work_dir=tmp_path)
        with pytest.raises(LLMInferenceError, match="not written"):
            wrapper._read_response(tmp_path / "nope.json")

    def test_read_response_empty_file(self, tmp_path: Path) -> None:
        wrapper = LLMWrapper(_llm_config(), work_dir=tmp_path)
        out = tmp_path / "llm_output.json"
        out.write_text("")
        with pytest.raises(LLMInferenceError, match="empty"):
            wrapper._read_response(out)


# ---------------------------------------------------------------------------
# LLMWrapper — generate
# ---------------------------------------------------------------------------


class TestLLMGenerate:
    def test_requires_non_empty_prompt(self, tmp_path: Path) -> None:
        wrapper = LLMWrapper(_llm_config(), work_dir=tmp_path)
        with pytest.raises(LLMInferenceError, match="empty"):
            wrapper.generate("")


# ---------------------------------------------------------------------------
# load_model_config
# ---------------------------------------------------------------------------


class TestLoadModelConfig:
    def test_loads_from_yaml(self, tmp_path: Path) -> None:
        cfg = tmp_path / "settings.yaml"
        cfg.write_text(
            textwrap.dedent("""\
                models:
                  vlm:
                    name: test-vlm
                    container: test/vlm:latest
                    max_tokens: 50
                    container_command:
                      - echo
                      - "{input_image}"
                  llm:
                    name: test-llm
                    container: test/llm:latest
                    max_tokens: 80
                    temperature: 0.5
                    container_command:
                      - echo
                      - "{prompt}"
            """)
        )
        result = load_model_config(cfg)
        assert result["vlm"].name == "test-vlm"
        assert result["vlm"].max_tokens == 50
        assert result["llm"].name == "test-llm"
        assert result["llm"].temperature == 0.5

    def test_raises_on_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_model_config(tmp_path / "nonexistent.yaml")

    def test_loads_real_settings(self) -> None:
        """verify the actual configs/settings.yaml can be loaded."""
        from edgechef.models.model_config import DEFAULT_CONFIG_PATH

        if not DEFAULT_CONFIG_PATH.exists():
            pytest.skip("configs/settings.yaml not available")
        result = load_model_config()
        assert "vlm" in result
        assert "llm" in result
        assert result["vlm"].container
        assert result["llm"].container
