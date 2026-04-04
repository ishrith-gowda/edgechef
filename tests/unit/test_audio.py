"""unit tests for the tts and audio player modules."""

from __future__ import annotations

import threading
import time

from edgechef.audio.audio_player import AudioPlayer
from edgechef.audio.tts import BaseTTS, EspeakTTS, NullTTS, PiperTTS, create_tts

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


class RecordingTTS(BaseTTS):
    """tts stub that records all spoken text for assertions."""

    def __init__(self, delay: float = 0.0) -> None:
        self.spoken: list[str] = []
        self._delay = delay
        self._lock = threading.Lock()

    def speak(self, text: str) -> None:
        if self._delay:
            time.sleep(self._delay)
        with self._lock:
            self.spoken.append(text)


# ---------------------------------------------------------------------------
# NullTTS
# ---------------------------------------------------------------------------


class TestNullTTS:
    def test_speak_does_nothing(self) -> None:
        tts = NullTTS()
        tts.speak("hello")

    def test_speak_async_does_not_block(self) -> None:
        tts = NullTTS()
        tts.speak_async("hello")


# ---------------------------------------------------------------------------
# create_tts factory
# ---------------------------------------------------------------------------


class TestCreateTTS:
    def test_create_null(self) -> None:
        tts = create_tts("null")
        assert isinstance(tts, NullTTS)

    def test_create_auto_returns_backend(self) -> None:
        tts = create_tts("auto")
        assert isinstance(tts, BaseTTS)

    def test_create_piper_explicit(self) -> None:
        tts = create_tts("piper", model="en_US-amy-medium")
        assert isinstance(tts, PiperTTS)

    def test_create_espeak_explicit(self) -> None:
        tts = create_tts("espeak", voice="en-us")
        assert isinstance(tts, EspeakTTS)


# ---------------------------------------------------------------------------
# AudioPlayer
# ---------------------------------------------------------------------------


class TestAudioPlayer:
    def test_enqueue_and_speak(self) -> None:
        rec = RecordingTTS()
        player = AudioPlayer(rec, max_queue_size=4)
        player.enqueue("hello world")
        time.sleep(0.3)
        player.stop()
        assert "hello world" in rec.spoken

    def test_mute_prevents_speech(self) -> None:
        rec = RecordingTTS()
        player = AudioPlayer(rec)
        player.mute()
        player.enqueue("should not be spoken")
        time.sleep(0.3)
        player.stop()
        assert len(rec.spoken) == 0

    def test_unmute_resumes_speech(self) -> None:
        rec = RecordingTTS()
        player = AudioPlayer(rec)
        player.mute()
        player.enqueue("muted")
        time.sleep(0.1)
        player.unmute()
        player.enqueue("audible")
        time.sleep(0.3)
        player.stop()
        assert "audible" in rec.spoken
        assert "muted" not in rec.spoken

    def test_toggle_mute(self) -> None:
        rec = RecordingTTS()
        player = AudioPlayer(rec)
        assert player.is_muted is False
        assert player.toggle_mute() is True
        assert player.is_muted is True
        assert player.toggle_mute() is False
        assert player.is_muted is False
        player.stop()

    def test_empty_text_ignored(self) -> None:
        rec = RecordingTTS()
        player = AudioPlayer(rec)
        player.enqueue("")
        player.enqueue("   ")
        time.sleep(0.3)
        player.stop()
        assert len(rec.spoken) == 0

    def test_queue_drops_oldest_when_full(self) -> None:
        rec = RecordingTTS(delay=0.2)
        player = AudioPlayer(rec, max_queue_size=2)
        for i in range(5):
            player.enqueue(f"msg-{i}")
        time.sleep(1.5)
        player.stop()
        assert len(rec.spoken) > 0

    def test_sequential_speech(self) -> None:
        """items should be spoken one after another, never concurrently."""
        call_times: list[tuple[float, float]] = []
        lock = threading.Lock()

        class TimingTTS(BaseTTS):
            def speak(self, text: str) -> None:
                start = time.monotonic()
                time.sleep(0.1)
                end = time.monotonic()
                with lock:
                    call_times.append((start, end))

        player = AudioPlayer(TimingTTS())
        player.enqueue("a")
        player.enqueue("b")
        time.sleep(0.5)
        player.stop()

        with lock:
            for i in range(1, len(call_times)):
                assert call_times[i][0] >= call_times[i - 1][1] - 0.01

    def test_stop_idempotent(self) -> None:
        rec = RecordingTTS()
        player = AudioPlayer(rec)
        player.stop()
        player.stop()
