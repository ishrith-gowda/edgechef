from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import pytest

from edgechef.models.llm_wrapper import LLMInferenceError, LLMWrapper
from edgechef.models.model_config import LLMConfig, VLMConfig
from edgechef.models.vlm_wrapper import VLMWrapper


def test_vlm_command_template_substitution(tmp_path: Path) -> None:
    config = VLMConfig(
        name="nanovlm",
        container="dustynv/nano_llm:r36.2.0",
        container_command=[
            "python3",
            "-m",
            "nano_llm.infer",
            "--image",
            "{input_image}",
            "--output",
            "{output_json}",
        ],
    )
    wrapper = VLMWrapper(config, work_dir=tmp_path)
    image_path = tmp_path / "test.png"
    image_path.write_text("dummy")
    command = wrapper._build_docker_command(image_path, tmp_path / "vlm_output.json", prompt=None)

    assert command[0:5] == ["docker", "run", "--rm", "--gpus", "all"]
    assert "dustynv/nano_llm:r36.2.0" in command
    assert "/workspace/test.png" in command
    assert "/workspace/vlm_output.json" in command


def test_llm_command_template_substitution(tmp_path: Path) -> None:
    config = LLMConfig(
        name="llama-3.2-3b-int4",
        container="nvcr.io/nvidia/tensorrt-llm:latest",
        container_command=[
            "python3",
            "-m",
            "tensorrt_llm.inference",
            "--prompt",
            "{prompt}",
            "--output",
            "{output_json}",
        ],
    )
    wrapper = LLMWrapper(config, work_dir=tmp_path)
    command = wrapper._build_docker_command("hello world", None, tmp_path / "llm_output.json")

    assert command[0:5] == ["docker", "run", "--rm", "--gpus", "all"]
    assert "nvcr.io/nvidia/tensorrt-llm:latest" in command
    assert "hello world" in command
    assert "/workspace/llm_output.json" in command


def test_vlm_read_caption_json(tmp_path: Path) -> None:
    config = VLMConfig(
        name="nanovlm",
        container="dustynv/nano_llm:r36.2.0",
        container_command=["echo", "hello"],
    )
    wrapper = VLMWrapper(config, work_dir=tmp_path)
    output_path = tmp_path / "vlm_output.json"
    output_path.write_text(json.dumps({"caption": "a real caption"}))

    assert wrapper._read_caption(output_path) == "a real caption"


def test_llm_read_response_plain_text(tmp_path: Path) -> None:
    config = LLMConfig(
        name="llama-3.2-3b-int4",
        container="nvcr.io/nvidia/tensorrt-llm:latest",
        container_command=["echo", "hello"],
    )
    wrapper = LLMWrapper(config, work_dir=tmp_path)
    output_path = tmp_path / "llm_output.json"
    output_path.write_text("a real llm response")

    assert wrapper._read_response(output_path) == "a real llm response"


def test_llm_generate_requires_prompt(tmp_path: Path) -> None:
    config = LLMConfig(
        name="llama-3.2-3b-int4",
        container="nvcr.io/nvidia/tensorrt-llm:latest",
        container_command=["echo", "hello"],
    )
    wrapper = LLMWrapper(config, work_dir=tmp_path)

    with pytest.raises(LLMInferenceError):
        wrapper.generate("")


def test_vlm_infer_raises_on_missing_image(tmp_path: Path) -> None:
    config = VLMConfig(
        name="nanovlm",
        container="dustynv/nano_llm:r36.2.0",
        container_command=["echo", "hello"],
    )
    wrapper = VLMWrapper(config, work_dir=tmp_path)

    with pytest.raises(FileNotFoundError):
        wrapper.infer(tmp_path / "missing.png")


@mock.patch("edgechef.models.vlm_wrapper.VLMWrapper._run_container")
def test_vlm_infer_runs_container(mock_run_container: mock.Mock, tmp_path: Path) -> None:
    def fake_run(self, command):
        tempdir = Path(command[6].split(":")[0])
        output_path = tempdir / "vlm_output.json"
        output_path.write_text(json.dumps({"caption": "real caption"}), encoding="utf-8")

    mock_run_container.side_effect = fake_run
    config = VLMConfig(
        name="nanovlm",
        container="dustynv/nano_llm:r36.2.0",
        container_command=[
            "python3",
            "-m",
            "nano_llm.infer",
            "--image",
            "{input_image}",
            "--output",
            "{output_json}",
        ],
    )
    wrapper = VLMWrapper(config, work_dir=tmp_path)
    dummy_image = tmp_path / "image.png"
    dummy_image.write_text("dummy")

    result = wrapper.infer(dummy_image)
    assert result == "real caption"
