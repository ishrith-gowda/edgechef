"""unit tests for caption buffer."""

from __future__ import annotations

import time

import pytest

from edgechef.pipeline.caption_buffer import CaptionBuffer


class TestCaptionBuffer:
    def test_init_defaults(self) -> None:
        buf = CaptionBuffer()
        assert len(buf) == 0

    def test_init_invalid_triggers(self) -> None:
        err_match = "compaction_size must be less than compaction_trigger"
        with pytest.raises(ValueError, match=err_match):
            CaptionBuffer(capacity=10, compaction_trigger=5, compaction_size=5)

    def test_add_and_get_all(self) -> None:
        buf = CaptionBuffer(capacity=5)
        t = time.time()
        buf.add("first caption", timestamp=t, frame_index=0)
        buf.add("second caption", timestamp=t + 1, frame_index=1)

        items = buf.get_all()
        assert len(items) == 2
        assert items[0].data.text == "first caption"
        assert items[1].data.text == "second caption"

    def test_get_latest(self) -> None:
        buf = CaptionBuffer(capacity=5)
        t = time.time()
        for i in range(4):
            buf.add(f"caption {i}", timestamp=t + i, frame_index=i)

        latest = buf.get_latest(2)
        assert len(latest) == 2
        assert latest[-1].data.text == "caption 3"

    def test_len(self) -> None:
        buf = CaptionBuffer(capacity=5)
        assert len(buf) == 0
        buf.add("one", timestamp=1.0, frame_index=0)
        assert len(buf) == 1

    def test_no_compaction_without_compactor(self) -> None:
        """buffer should fill normally when no compactor is set."""
        buf = CaptionBuffer(capacity=10, compaction_trigger=5, compaction_size=3)
        t = time.time()
        for i in range(8):
            buf.add(f"caption {i}", timestamp=t + i, frame_index=i)
        # no compactor set — buffer should not shrink beyond capacity behavior
        assert len(buf) <= 10

    def test_compaction_triggered(self) -> None:
        """compaction should replace oldest N entries with summary."""
        buf = CaptionBuffer(capacity=10, compaction_trigger=5, compaction_size=3)
        summary_calls = []

        def compactor(items):
            summary_calls.append(len(items))
            return "summary of " + ", ".join(i.data.text for i in items)

        buf.set_compactor(compactor)

        t = time.time()
        # add 5 items to trigger compaction
        for i in range(5):
            buf.add(f"caption {i}", timestamp=t + i, frame_index=i)

        # compaction should have fired
        assert len(summary_calls) == 1
        assert summary_calls[0] == 3

        # buffer should have: 1 summary + 2 remaining original
        items = buf.get_all()
        assert len(items) == 3
        assert "summary" in items[0].data.text
        assert items[1].data.text == "caption 3"
        assert items[2].data.text == "caption 4"

    def test_frame_index_preserved(self) -> None:
        buf = CaptionBuffer(capacity=5)
        buf.add("test", timestamp=1.0, frame_index=42)
        assert buf.get_all()[0].data.frame_index == 42

    def test_caption_timestamp_preserved(self) -> None:
        buf = CaptionBuffer(capacity=5)
        ts = 1234567890.123
        buf.add("test", timestamp=ts, frame_index=0)
        assert buf.get_all()[0].data.timestamp == ts
