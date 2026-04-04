"""audio player: queue-based audio output that prevents overlapping speech."""

from __future__ import annotations

import contextlib
import threading
from queue import Empty, Queue

from edgechef.audio.tts import BaseTTS


class AudioPlayer:
    """queued audio player that serialises tts calls to avoid overlap.

    wraps a BaseTTS backend and feeds it text from a bounded queue.
    a single worker thread pulls items and blocks until each utterance
    finishes before starting the next.  the queue drops the oldest
    item when full so the most recent guidance is always spoken.

    args:
        tts: the tts backend to use for synthesis
        max_queue_size: maximum queued utterances (oldest dropped when full)
    """

    def __init__(self, tts: BaseTTS, max_queue_size: int = 4) -> None:
        self._tts = tts
        self._queue: Queue[str] = Queue(maxsize=max_queue_size)
        self._muted = False
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker = threading.Thread(target=self._run, daemon=True, name="audio-player")
        self._worker.start()

    @property
    def is_muted(self) -> bool:
        """whether audio output is currently muted."""
        with self._lock:
            return self._muted

    def toggle_mute(self) -> bool:
        """toggle mute state, returning the new state."""
        with self._lock:
            self._muted = not self._muted
            if self._muted:
                self._drain_queue()
            return self._muted

    def mute(self) -> None:
        """mute audio output."""
        with self._lock:
            self._muted = True
            self._drain_queue()

    def unmute(self) -> None:
        """unmute audio output."""
        with self._lock:
            self._muted = False

    def enqueue(self, text: str) -> None:
        """add text to the speech queue.

        if the queue is full the oldest item is dropped.
        if muted, the text is silently discarded.
        """
        if not text or not text.strip():
            return
        with self._lock:
            if self._muted:
                return
        if self._queue.full():
            with contextlib.suppress(Empty):
                self._queue.get_nowait()
        with contextlib.suppress(Exception):
            self._queue.put_nowait(text)

    def stop(self) -> None:
        """stop the worker thread."""
        self._stop_event.set()
        self._queue.put_nowait("")  # unblock the worker
        self._worker.join(timeout=5.0)

    def _run(self) -> None:
        """worker loop: pull text and speak sequentially."""
        while not self._stop_event.is_set():
            try:
                text = self._queue.get(timeout=1.0)
            except Empty:
                continue
            if self._stop_event.is_set():
                break
            with self._lock:
                if self._muted or not text.strip():
                    continue
            with contextlib.suppress(Exception):
                self._tts.speak(text)

    def _drain_queue(self) -> None:
        """remove all pending items from the queue (caller holds lock)."""
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except Empty:
                break
