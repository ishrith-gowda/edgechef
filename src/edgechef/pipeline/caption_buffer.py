"""caption buffer: manages the rolling window of VLM captions with LLM-driven compaction."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from edgechef.utils.ring_buffer import RingBuffer, TimestampedItem


@dataclass
class Caption:
    """a single captioned frame."""

    text: str
    timestamp: float
    frame_index: int


class CaptionBuffer:
    """rolling window of captions backed by a ring buffer.

    when the buffer reaches the compaction_trigger, the oldest
    compaction_size captions are summarized into one entry via a
    user-supplied compactor callable, keeping the context window bounded.

    args:
        capacity: maximum number of captions to hold
        compaction_trigger: add count at which compaction is attempted
        compaction_size: number of oldest entries to collapse per compaction

    example:
        >>> buf = CaptionBuffer(capacity=30, compaction_trigger=25, compaction_size=10)
        >>> buf.add("pan with onions", timestamp=1.0, frame_index=0)
        >>> entries = buf.get_all()
    """

    def __init__(
        self,
        capacity: int = 30,
        compaction_trigger: int = 25,
        compaction_size: int = 10,
    ) -> None:
        if compaction_size >= compaction_trigger:
            raise ValueError("compaction_size must be less than compaction_trigger")

        self._buffer: RingBuffer[Caption] = RingBuffer(capacity=capacity)
        self._compaction_trigger = compaction_trigger
        self._compaction_size = compaction_size
        self._compactor: _Compactor | None = None

    def set_compactor(self, compactor: _Compactor) -> None:
        """register the callable used to summarize old captions."""
        self._compactor = compactor

    def add(self, text: str, timestamp: float, frame_index: int) -> None:
        """add a new caption to the buffer, triggering compaction if needed.

        args:
            text: caption text from VLM
            timestamp: unix timestamp of the captured frame
            frame_index: sequential frame counter
        """
        caption = Caption(text=text, timestamp=timestamp, frame_index=frame_index)
        self._buffer.append(caption, timestamp)

        if len(self._buffer) >= self._compaction_trigger and self._compactor is not None:
            self._compact()

    def get_all(self) -> list[TimestampedItem[Caption]]:
        """return all captions oldest to newest."""
        return self._buffer.get_all()

    def get_latest(self, n: int = 1) -> list[TimestampedItem[Caption]]:
        """return the n most recent captions."""
        return self._buffer.get_latest(n)

    def __len__(self) -> int:
        return len(self._buffer)

    def _compact(self) -> None:
        """summarize oldest compaction_size captions into one entry."""
        oldest = self._buffer.get_oldest(self._compaction_size)
        if not oldest:
            return

        summary_text = self._compactor(oldest)  # type: ignore[misc]
        summary_timestamp = oldest[0].timestamp  # keep earliest timestamp for ordering

        self._buffer.compact_oldest(
            n=self._compaction_size,
            replacement=Caption(
                text=summary_text,
                timestamp=summary_timestamp,
                frame_index=-1,  # -1 signals a compacted summary entry
            ),
            timestamp=summary_timestamp,
        )


_Compactor = Callable[[list[TimestampedItem[Caption]]], str]
