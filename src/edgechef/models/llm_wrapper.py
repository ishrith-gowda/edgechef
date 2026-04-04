from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path

from .model_config import LLMConfig


class LLMInferenceError(RuntimeError):
    pass


class LLMWrapper:
    def __init__(self, config: LLMConfig, work_dir: str | Path = Path.cwd()):
        self.config = config
        self.work_dir = Path(work_dir).resolve()

    def generate(self, prompt: str, context: str | None = None) -> str:
        if not prompt:
            raise LLMInferenceError("Prompt must not be empty")

        with tempfile.TemporaryDirectory(dir=self.work_dir) as tmpdir:
            output_path = Path(tmpdir) / "llm_output.json"
            command = self._build_docker_command(prompt, context, output_path)
            self._run_container(command)
            return self._read_response(output_path)

    def _build_docker_command(
        self,
        prompt: str,
        context: str | None,
        output_path: Path,
    ) -> list[str]:
        container_output = f"/workspace/{output_path.name}"
        prompt_text = prompt if context is None else f"{prompt}\n{context}"
        if not self.config.container_command:
            raise LLMInferenceError(
                "LLM container_command is not configured. "
                "Set models.llm.container_command in configs/settings.yaml."
            )

        command = [
            part.format(prompt=prompt_text, output_json=container_output)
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
            f"{output_path.parent.resolve()}:/workspace",
            self.config.container,
            *command,
        ]

    def _run_container(self, command: Sequence[str]) -> None:
        docker_executable = shutil.which("docker") or "docker"
        process = subprocess.run(  # noqa: S607
            list(command),
            capture_output=True,
            text=True,
            executable=docker_executable,
        )
        if process.returncode != 0:
            raise LLMInferenceError(
                "LLM container failed:\n"
                f"command: {' '.join(command)}\n"
                f"stdout: {process.stdout}\n"
                f"stderr: {process.stderr}"
            )

    def verify_container_available(self) -> bool:
        docker_executable = shutil.which("docker") or "docker"
        process = subprocess.run(  # nosec
            [docker_executable, "image", "inspect", self.config.container],
            capture_output=True,
            text=True,
        )
        return process.returncode == 0

    def _read_response(self, output_path: Path) -> str:
        if not output_path.exists():
            raise LLMInferenceError(f"LLM output file was not written: {output_path}")

        content = output_path.read_text(encoding="utf-8").strip()
        if not content:
            raise LLMInferenceError("LLM output file is empty")

        try:
            payload = json.loads(content)
            for key in ("text", "response", "output", "result"):
                if key in payload:
                    return str(payload[key])
        except json.JSONDecodeError:
            pass

        return content
