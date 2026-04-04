"""unit tests for ring buffer."""

import pytest

from edgechef.utils.ring_buffer import RingBuffer


class TestRingBuffer:
    """tests for RingBuffer class."""

    def test_init_valid_capacity(self) -> None:
        """test initialization with valid capacity."""
        buffer = RingBuffer[str](capacity=10)
        assert buffer.capacity == 10
        assert len(buffer) == 0

    def test_init_invalid_capacity(self) -> None:
        """test initialization with invalid capacity raises error."""
        with pytest.raises(ValueError, match="capacity must be positive"):
            RingBuffer[str](capacity=0)

        with pytest.raises(ValueError, match="capacity must be positive"):
            RingBuffer[str](capacity=-1)

    def test_append_single_item(self) -> None:
        """test appending a single item."""
        buffer = RingBuffer[str](capacity=3)
        evicted = buffer.append("first", 1.0)

        assert evicted is None
        assert len(buffer) == 1
        assert buffer.get_all()[0].data == "first"
        assert buffer.get_all()[0].timestamp == 1.0

    def test_append_multiple_items(self) -> None:
        """test appending multiple items without overflow."""
        buffer = RingBuffer[str](capacity=3)
        buffer.append("first", 1.0)
        buffer.append("second", 2.0)
        buffer.append("third", 3.0)

        assert len(buffer) == 3
        items = buffer.get_all()
        assert [i.data for i in items] == ["first", "second", "third"]

    def test_append_with_eviction(self) -> None:
        """test that oldest item is evicted when full."""
        buffer = RingBuffer[str](capacity=3)
        buffer.append("first", 1.0)
        buffer.append("second", 2.0)
        buffer.append("third", 3.0)

        evicted = buffer.append("fourth", 4.0)

        assert evicted is not None
        assert evicted.data == "first"
        assert len(buffer) == 3
        items = buffer.get_all()
        assert [i.data for i in items] == ["second", "third", "fourth"]

    def test_is_full(self) -> None:
        """test is_full method."""
        buffer = RingBuffer[str](capacity=2)
        assert not buffer.is_full()

        buffer.append("first", 1.0)
        assert not buffer.is_full()

        buffer.append("second", 2.0)
        assert buffer.is_full()

    def test_get_latest(self) -> None:
        """test getting most recent items."""
        buffer = RingBuffer[str](capacity=5)
        for i in range(5):
            buffer.append(f"item{i}", float(i))

        latest = buffer.get_latest(2)
        assert len(latest) == 2
        assert [i.data for i in latest] == ["item3", "item4"]

    def test_get_oldest(self) -> None:
        """test getting oldest items."""
        buffer = RingBuffer[str](capacity=5)
        for i in range(5):
            buffer.append(f"item{i}", float(i))

        oldest = buffer.get_oldest(2)
        assert len(oldest) == 2
        assert [i.data for i in oldest] == ["item0", "item1"]

    def test_clear(self) -> None:
        """test clearing the buffer."""
        buffer = RingBuffer[str](capacity=3)
        buffer.append("first", 1.0)
        buffer.append("second", 2.0)

        buffer.clear()

        assert len(buffer) == 0
        assert not buffer.is_full()

    def test_compact_oldest(self) -> None:
        """test compacting oldest items."""
        buffer = RingBuffer[str](capacity=5)
        for i in range(5):
            buffer.append(f"item{i}", float(i))

        removed = buffer.compact_oldest(3, "summary", 0.5)

        assert len(removed) == 3
        assert [i.data for i in removed] == ["item0", "item1", "item2"]
        assert len(buffer) == 3

        items = buffer.get_all()
        assert items[0].data == "summary"
        assert items[1].data == "item3"
        assert items[2].data == "item4"

    def test_compact_oldest_invalid_n(self) -> None:
        """test compact with invalid n raises error."""
        buffer = RingBuffer[str](capacity=3)
        buffer.append("first", 1.0)

        with pytest.raises(ValueError):
            buffer.compact_oldest(0, "summary", 0.5)

        with pytest.raises(ValueError):
            buffer.compact_oldest(5, "summary", 0.5)
