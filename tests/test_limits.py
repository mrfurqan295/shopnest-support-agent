"""Rate limits and session expiry, with a clock the test moves by hand."""

from __future__ import annotations

from app.limits import RateLimiter
from app.sessions import IDLE_SECONDS, SessionStore


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_the_limit_counts_the_last_minute() -> None:
    clock = Clock()
    limiter = RateLimiter(clock=clock)
    assert [limiter.allow("a", 2) for _ in range(3)] == [True, True, False]
    assert limiter.allow("b", 2)
    clock.now += 61
    assert limiter.allow("a", 2)


def test_refused_requests_do_not_extend_the_wait() -> None:
    clock = Clock()
    limiter = RateLimiter(clock=clock)
    limiter.allow("a", 1)
    for _ in range(5):
        clock.now += 10
        assert not limiter.allow("a", 1)
    clock.now += 11
    assert limiter.allow("a", 1)


def test_old_keys_are_forgotten() -> None:
    clock = Clock()
    limiter = RateLimiter(clock=clock)
    for number in range(50):
        limiter.allow(f"visitor {number}", 5)
    clock.now += 61
    limiter.allow("somebody", 5)
    assert len(limiter) == 1


def test_a_session_ends_after_an_hour_without_messages() -> None:
    clock = Clock()
    store = SessionStore(clock=clock)
    token = store.create(1)
    clock.now += IDLE_SECONDS - 1
    assert store.get(token) is not None
    clock.now += IDLE_SECONDS - 1
    assert store.get(token) is not None
    clock.now += IDLE_SECONDS + 1
    assert store.get(token) is None
