"""unit tests for frame sampler."""

from __future__ import annotations

import threading
import time
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from edgechef.capture.frame_sampler import CapturedFrame, FrameSampler, FrameSamplerConfig


class TestFrameSamplerConfig:
    def test_defaults(self) -> None:
        config = FrameSamplerConfig()
        assert config.device == 0
        assert config.fps == 0.5
        assert config.width == 1280
        assert config.height == 720
        assert config.queue_maxsize == 4
        assert config.save_dir is None

    def test_custom_values(self) -> None:
        config = FrameSamplerConfig(device=1, fps=2.0, width=640, height=480)
        assert config.device == 1
        assert config.fps == 2.0


class TestFrameSampler:
    def _make_mock_cap(self, frame: np.ndarray | None = None, open_ok: bool = True) -> MagicMock:
        cap = MagicMock()
        cap.isOpened.return_value = open_ok
        if frame is None:
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cap.read.return_value = (True, frame)
        return cap

    def test_start_raises_when_camera_unavailable(self) -> None:
        config = FrameSamplerConfig(device=99)
        sampler = FrameSampler(config)
        with patch("cv2.VideoCapture") as mock_cap_cls:
            mock_cap_cls.return_value = self._make_mock_cap(open_ok=False)
            with pytest.raises(RuntimeError, match="cannot open camera device"):
                sampler.start()

    def test_is_running_before_start(self) -> None:
        sampler = FrameSampler(FrameSamplerConfig())
        assert not sampler.is_running

    def test_start_stop(self) -> None:
        config = FrameSamplerConfig(fps=10.0)
        sampler = FrameSampler(config)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        with patch("cv2.VideoCapture") as mock_cap_cls:
            mock_cap_cls.return_value = self._make_mock_cap(frame=frame)
            sampler.start()
            assert sampler.is_running
            # wait for at least one frame
            captured = sampler.get_frame(timeout=2.0)
            assert captured is not None
            sampler.stop()
            assert not sampler.is_running

    def test_captured_frame_metadata(self) -> None:
        config = FrameSamplerConfig(fps=20.0)
        sampler = FrameSampler(config)
        fake_frame = np.ones((480, 640, 3), dtype=np.uint8) * 128

        with patch("cv2.VideoCapture") as mock_cap_cls:
            mock_cap_cls.return_value = self._make_mock_cap(frame=fake_frame)
            sampler.start()
            captured = sampler.get_frame(timeout=2.0)
            sampler.stop()

        assert captured is not None
        assert isinstance(captured, CapturedFrame)
        assert captured.frame_index == 0
        assert captured.timestamp > 0
        assert captured.frame.shape == fake_frame.shape

    def test_get_frame_returns_none_on_timeout(self) -> None:
        """get_frame returns None when the sampler has never been started."""
        sampler = FrameSampler(FrameSamplerConfig())
        result = sampler.get_frame(timeout=0.05)
        assert result is None

    def test_context_manager(self) -> None:
        config = FrameSamplerConfig(fps=20.0)
        with patch("cv2.VideoCapture") as mock_cap_cls:
            mock_cap_cls.return_value = self._make_mock_cap()
            with FrameSampler(config) as sampler:
                assert sampler.is_running
            assert not sampler.is_running

    def test_start_twice_is_noop(self) -> None:
        config = FrameSamplerConfig(fps=20.0)
        with patch("cv2.VideoCapture") as mock_cap_cls:
            mock_cap_cls.return_value = self._make_mock_cap()
            sampler = FrameSampler(config)
            sampler.start()
            thread_before = sampler._thread
            sampler.start()  # second call should be a no-op
            assert sampler._thread is thread_before
            sampler.stop()
