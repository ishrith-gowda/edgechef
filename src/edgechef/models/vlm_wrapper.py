"""vlm wrapper: runs VLM inference via the Jetson AI Lab docker container."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .model_config import VLMConfig


class VLMInferenceError(RuntimeError):
    """raised when VLM container inference fails."""


class VLMWrapper:
    """wraps a VLM docker container for frame-to-caption inference.

    accepts images as file paths or numpy arrays, writes them to a
    temporary directory, invokes the container, and parses the output.

    args:
        config: VLM container configuration
        work_dir: host directory for temporary files
    """

    def __init__(self, config: VLMConfig, work_dir: str | Path | None = None) -> None:
        self.config = config
        self.work_dir = Path(work_dir).resolve() if work_dir else Path.cwd()

    def infer(self, image: str | Path | Any, prompt: str | None = None) -> str:
        """run VLM inference on an image and return the caption.

        args:
            image: file path or numpy ndarray (BGR)
            prompt: optional custom prompt for the VLM

        returns:
            caption text from the container
        """
        with tempfile.TemporaryDirectory(dir=self.work_dir) as tmpdir:
            tmp_path = Path(tmpdir)
            input_path = self._write_image(image, tmp_path)
            output_path = tmp_path / "vlm_output.json"
            command = self._build_docker_command(input_path, output_path, prompt)
            self._run_container(command)
            return self._read_caption(output_path)

    def _write_image(self, image: str | Path | Any, destination: Path) -> Path:
        """persist the input image to *destination* for the container."""
        try:
            import numpy as np  # noqa: PLC0415
        except ImportError:
            np = None  # type: ignore[assignment]

        if np is not None and isinstance(image, np.ndarray):
            import cv2  # noqa: PLC0415

            image_path = destination / "input.png"
            if not cv2.imwrite(str(image_path), image):
                raise VLMInferenceError("Failed to write image buffer to disk")
            return image_path

        image_path = Path(image)
        if not image_path.exists():
            raise FileNotFoundError(f"VLM input image does not exist: {image_path}")

        output_path = destination / image_path.name
        shutil.copy2(image_path, output_path)
        return output_path

    def _build_docker_command(
        self,
        input_path: Path,
        output_path: Path,
        prompt: str | None,
    ) -> list[str]:
        """assemble the full ``docker run`` command."""
        container_input = f"/workspace/{input_path.name}"
        container_output = f"/workspace/{output_path.name}"
        if not self.config.container_command:
            raise VLMInferenceError(
                "VLM container_command is not configured. "
                "Set models.vlm.container_command in configs/settings.yaml."
            )

        command = [
            part.format(
                input_image=container_input,
                output_json=container_output,
                prompt=prompt or "",
            )
            for part in self.config.container_command
        ]
        docker_executable = shutil.which("docker") or "docker"
        return [
            docker_executable,
            "run",
            "--rm",
            "--gpus",
            "all",
            "-v",
            f"{input_path.parent.resolve()}:/workspace",
            self.config.container,
            *command,
        ]

    def _run_container(self, command: Sequence[str]) -> None:
        """execute the docker command, raising on non-zero exit."""
        docker_executable = shutil.which("docker") or "docker"
        process = subprocess.run(  # noqa: S603
            list(command),
            capture_output=True,
            text=True,
            executable=docker_executable,
        )
        if process.returncode != 0:
            raise VLMInferenceError(
                "VLM container failed:\n"
                f"command: {' '.join(command)}\n"
                f"stdout: {process.stdout}\n"
                f"stderr: {process.stderr}"
            )

    def verify_container_available(self) -> bool:
        """check whether the container image exists locally."""
        docker_executable = shutil.which("docker") or "docker"
        process = subprocess.run(  # noqa: S603
            [docker_executable, "image", "inspect", self.config.container],
            capture_output=True,
            text=True,
        )
        return process.returncode == 0

    def _read_caption(self, output_path: Path) -> str:
        """parse the container output file and extract the caption."""
        if not output_path.exists():
            raise VLMInferenceError(f"VLM output file was not written: {output_path}")

        content = output_path.read_text(encoding="utf-8").strip()
        if not content:
            raise VLMInferenceError("VLM output file is empty")

        try:
            payload = json.loads(content)
            for key in ("caption", "text", "output", "result"):
                if key in payload:
                    return str(payload[key])
        except json.JSONDecodeError:
            pass

        return content
