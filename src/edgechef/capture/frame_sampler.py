"""frame sampler: captures frames from webcam at a configurable rate."""

from __future__ import annotations

import contextlib
import threading
import time
from dataclasses import dataclass
from queue import Empty, Queue

import cv2
import numpy as np


@dataclass
class CapturedFrame:
    """a single captured frame with metadata."""

    frame: np.ndarray
    timestamp: float
    frame_index: int


@dataclass
class FrameSamplerConfig:
    """configuration for frame sampler."""

    device: int = 0
    width: int = 1280
    height: int = 720
    fps: float = 0.5
    queue_maxsize: int = 4
    save_dir: str | None = None


class FrameSampler:
    """captures frames from a webcam at a configurable rate.

    runs in a background thread; caller retrieves frames via get_frame().

    example:
        >>> config = FrameSamplerConfig(device=0, fps=0.5)
        >>> sampler = FrameSampler(config)
        >>> sampler.start()
        >>> frame = sampler.get_frame(timeout=5.0)
        >>> sampler.stop()
    """

    def __init__(self, config: FrameSamplerConfig) -> None:
        self._config = config
        self._queue: Queue[CapturedFrame] = Queue(maxsize=config.queue_maxsize)
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._frame_index = 0
        self._cap: cv2.VideoCapture | None = None

    @property
    def is_running(self) -> bool:
        """whether the sampler background thread is active."""
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        """open camera and start background capture thread.

        raises:
            RuntimeError: if camera cannot be opened
        """
        if self.is_running:
            return

        self._cap = cv2.VideoCapture(self._config.device)
        if not self._cap.isOpened():
            raise RuntimeError(f"cannot open camera device {self._config.device}")

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._config.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._config.height)

        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._capture_loop, daemon=True, name="frame-sampler"
        )
        self._thread.start()

    def stop(self) -> None:
        """stop background thread and release camera."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def get_frame(self, timeout: float = 2.0) -> CapturedFrame | None:
        """retrieve the next captured frame.

        args:
            timeout: seconds to wait for a frame

        returns:
            captured frame or None if timeout expires
        """
        try:
            return self._queue.get(timeout=timeout)
        except Empty:
            return None

    def _capture_loop(self) -> None:
        """background loop: grab frames at the configured rate."""
        interval = 1.0 / self._config.fps
        next_capture = time.monotonic()

        while not self._stop_event.is_set():
            now = time.monotonic()
            if now < next_capture:
                time.sleep(min(next_capture - now, 0.05))
                continue

            if self._cap is None:
                break

            ret, frame = self._cap.read()
            if not ret:
                time.sleep(0.1)
                continue

            captured = CapturedFrame(
                frame=frame,
                timestamp=time.time(),
                frame_index=self._frame_index,
            )
            self._frame_index += 1

            if self._config.save_dir is not None:
                self._save_frame(captured)

            # drop oldest frame if queue is full to avoid stale data
            if self._queue.full():
                with contextlib.suppress(Empty):
                    self._queue.get_nowait()

            self._queue.put(captured)
            next_capture += interval

    def _save_frame(self, captured: CapturedFrame) -> None:
        """save frame to disk as jpeg."""
        from pathlib import Path

        save_path = Path(self._config.save_dir)  # type: ignore[arg-type]
        save_path.mkdir(parents=True, exist_ok=True)
        filename = save_path / f"frame_{captured.frame_index:06d}_{captured.timestamp:.3f}.jpg"
        cv2.imwrite(str(filename), captured.frame)

    def __enter__(self) -> FrameSampler:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()
