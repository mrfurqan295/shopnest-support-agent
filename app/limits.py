"""How many messages one visitor may send per minute."""

from __future__ import annotations

import time
from collections import defaultdict, deque
from collections.abc import Callable
from threading import Lock

WINDOW_SECONDS = 60


class RateLimiter:
    """Counts allowed requests per key. In memory, so it only works with one server process."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._allowed: defaultdict[str, deque[float]] = defaultdict(deque)
        self._lock = Lock()

    def allow(self, key: str, limit: int) -> bool:
        """Whether `key` has had fewer than `limit` requests in the last minute."""
        with self._lock:
            self._forget_old()
            times = self._allowed[key]
            if len(times) >= limit:
                return False
            times.append(self._clock())
            return True

    def _forget_old(self) -> None:
        oldest = self._clock() - WINDOW_SECONDS
        for key, times in list(self._allowed.items()):
            while times and times[0] < oldest:
                times.popleft()
            if not times:
                del self._allowed[key]

    def __len__(self) -> int:
        return len(self._allowed)
