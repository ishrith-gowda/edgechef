"""ring buffer implementation for caption storage."""

from dataclasses import dataclass
from typing import Generic, TypeVar

T = TypeVar("T")


@dataclass
class TimestampedItem(Generic[T]):
    """item with timestamp metadata."""

    timestamp: float
    data: T


class RingBuffer(Generic[T]):
    """fixed-size circular buffer with timestamp support.

    attributes:
        capacity: maximum number of items
        items: list of timestamped items

    example:
        >>> buffer = RingBuffer[str](capacity=3)
        >>> buffer.append("first", 1.0)
        >>> buffer.append("second", 2.0)
        >>> buffer.append("third", 3.0)
        >>> buffer.append("fourth", 4.0)  # evicts "first"
        >>> len(buffer)
        3
    """

    def __init__(self, capacity: int) -> None:
        """initialize ring buffer.

        args:
            capacity: maximum number of items to store

        raises:
            ValueError: if capacity is not positive
        """
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._capacity = capacity
        self._items: list[TimestampedItem[T]] = []

    @property
    def capacity(self) -> int:
        """return buffer capacity."""
        return self._capacity

    def __len__(self) -> int:
        """return current number of items."""
        return len(self._items)

    def is_full(self) -> bool:
        """check if buffer is at capacity."""
        return len(self._items) >= self._capacity

    def append(self, data: T, timestamp: float) -> TimestampedItem[T] | None:
        """add item to buffer, evicting oldest if full.

        args:
            data: item to add
            timestamp: timestamp for the item

        returns:
            evicted item if buffer was full, else None
        """
        evicted = None
        if self.is_full():
            evicted = self._items.pop(0)
        self._items.append(TimestampedItem(timestamp=timestamp, data=data))
        return evicted

    def get_all(self) -> list[TimestampedItem[T]]:
        """return all items in order (oldest to newest)."""
        return list(self._items)

    def get_latest(self, n: int = 1) -> list[TimestampedItem[T]]:
        """return the n most recent items.

        args:
            n: number of items to return

        returns:
            list of most recent items (oldest to newest)
        """
        return self._items[-n:]

    def get_oldest(self, n: int = 1) -> list[TimestampedItem[T]]:
        """return the n oldest items.

        args:
            n: number of items to return

        returns:
            list of oldest items
        """
        return self._items[:n]

    def clear(self) -> None:
        """remove all items from buffer."""
        self._items.clear()

    def compact_oldest(self, n: int, replacement: T, timestamp: float) -> list[TimestampedItem[T]]:
        """replace oldest n items with a single compacted item.

        args:
            n: number of oldest items to compact
            replacement: compacted item to insert
            timestamp: timestamp for compacted item

        returns:
            list of removed items
        """
        if n <= 0 or n > len(self._items):
            raise ValueError(f"n must be between 1 and {len(self._items)}")

        removed = self._items[:n]
        self._items = self._items[n:]
        self._items.insert(0, TimestampedItem(timestamp=timestamp, data=replacement))
        return removed
