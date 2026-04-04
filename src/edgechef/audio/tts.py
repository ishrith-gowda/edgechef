"""tts: text-to-speech output via piper-tts or espeak."""

from __future__ import annotations

import contextlib
import shutil
import subprocess
import threading
from abc import ABC, abstractmethod


class BaseTTS(ABC):
    """abstract base for text-to-speech backends."""

    @abstractmethod
    def speak(self, text: str) -> None:
        """speak text synchronously (blocks until audio completes)."""

    def speak_async(self, text: str) -> None:
        """speak text in a background thread (non-blocking)."""
        threading.Thread(target=self.speak, args=(text,), daemon=True).start()


class PiperTTS(BaseTTS):
    """tts backend using piper-tts (high-quality neural tts).

    piper is installed separately. this calls the `piper` binary, pipes
    the text to it, and plays audio via aplay.

    args:
        model: piper voice model name or path (e.g. "en_US-amy-medium")
        rate: speech rate multiplier (1.0 = normal)
    """

    def __init__(self, model: str = "en_US-amy-medium", rate: float = 1.0) -> None:
        self._model = model
        self._rate = rate

    def speak(self, text: str) -> None:
        """synthesize and play speech via piper | aplay pipeline."""
        if not text.strip():
            return

        piper_cmd = ["piper", "--model", self._model, "--output-raw"]
        aplay_cmd = ["aplay", "-r", "22050", "-f", "S16_LE", "-t", "raw", "-"]

        try:
            piper_proc = subprocess.Popen(
                piper_cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
            aplay_proc = subprocess.Popen(
                aplay_cmd,
                stdin=piper_proc.stdout,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            piper_proc.stdin.write(text.encode())  # type: ignore[union-attr]
            piper_proc.stdin.close()  # type: ignore[union-attr]
            piper_proc.wait()
            aplay_proc.wait()
        except (FileNotFoundError, OSError):
            pass


class EspeakTTS(BaseTTS):
    """tts backend using espeak-ng (lightweight, available on most linux systems).

    args:
        voice: espeak voice name (e.g. "en-us", "en+f3")
        speed: words per minute (default 150)
        amplitude: volume 0-200 (default 100)
    """

    def __init__(self, voice: str = "en-us", speed: int = 150, amplitude: int = 100) -> None:
        self._voice = voice
        self._speed = speed
        self._amplitude = amplitude

    def speak(self, text: str) -> None:
        """synthesize and play speech via espeak-ng."""
        if not text.strip():
            return

        cmd = [
            "espeak-ng",
            "-v",
            self._voice,
            "-s",
            str(self._speed),
            "-a",
            str(self._amplitude),
            text,
        ]
        with contextlib.suppress(FileNotFoundError):
            subprocess.run(cmd, check=False, capture_output=True)


class NullTTS(BaseTTS):
    """no-op tts backend for testing or when audio is disabled."""

    def speak(self, text: str) -> None:  # noqa: ARG002
        pass


def create_tts(engine: str = "auto", **kwargs: object) -> BaseTTS:
    """factory: create the best available tts backend.

    args:
        engine: "piper", "espeak", "null", or "auto" (picks best available)
        **kwargs: forwarded to the selected backend

    returns:
        a tts backend instance
    """
    if engine == "null":
        return NullTTS()
    if engine == "piper":
        return PiperTTS(**kwargs)  # type: ignore[arg-type]
    if engine == "espeak":
        return EspeakTTS(**kwargs)  # type: ignore[arg-type]

    # auto: prefer piper if available, then espeak, then null
    if shutil.which("piper"):
        piper_kwargs = {k: v for k, v in kwargs.items() if k in ("model", "rate")}
        return PiperTTS(**piper_kwargs)
    if shutil.which("espeak-ng") or shutil.which("espeak"):
        espeak_kwargs = {k: v for k, v in kwargs.items() if k in ("voice", "speed", "amplitude")}
        return EspeakTTS(**espeak_kwargs)
    return NullTTS()
