"""Who is chatting. Sessions live in memory, so a restart logs everyone out."""

from __future__ import annotations

import re
import secrets
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from threading import Lock

from support_agent.llm import Message

HISTORY_MESSAGES = 10
# An open browser tab shouldn't stay signed in forever.
IDLE_SECONDS = 60 * 60

_SOURCE_NUMBERS = re.compile(r"\s*\[\d+(?:\s*,\s*\d+)*\]")


@dataclass
class Session:
    customer_id: int
    history: list[Message] = field(default_factory=list)
    last_used: float = 0.0

    def remember(self, role: str, text: str) -> None:
        """Keep the newest messages. Source numbers start again every turn, so they go."""
        content = _SOURCE_NUMBERS.sub("", text) if role == "assistant" else text
        self.history = [*self.history, {"role": role, "content": content}][-HISTORY_MESSAGES:]


class SessionStore:
    """Maps the random token in the cookie to a session."""

    def __init__(
        self, max_sessions: int = 1000, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._max = max_sessions
        self._clock = clock
        self._sessions: OrderedDict[str, Session] = OrderedDict()
        self._lock = Lock()

    def create(self, customer_id: int) -> str:
        token = secrets.token_urlsafe(32)
        with self._lock:
            self._sessions[token] = Session(customer_id, last_used=self._clock())
            while len(self._sessions) > self._max:
                self._sessions.popitem(last=False)
        return token

    def get(self, token: str | None) -> Session | None:
        with self._lock:
            session = self._sessions.get(token or "")
            if token is None or session is None:
                return None
            if self._clock() - session.last_used > IDLE_SECONDS:
                del self._sessions[token]
                return None
            session.last_used = self._clock()
            self._sessions.move_to_end(token)
            return session

    def drop(self, token: str | None) -> None:
        with self._lock:
            self._sessions.pop(token or "", None)
