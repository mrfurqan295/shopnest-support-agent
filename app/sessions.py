"""Who is chatting. Sessions live in memory, so a restart logs everyone out."""

from __future__ import annotations

import re
import secrets
from collections import OrderedDict
from dataclasses import dataclass, field
from threading import Lock

from support_agent.llm import Message

HISTORY_MESSAGES = 10

_SOURCE_NUMBERS = re.compile(r"\s*\[\d+(?:\s*,\s*\d+)*\]")


@dataclass
class Session:
    customer_id: int
    history: list[Message] = field(default_factory=list)

    def remember(self, role: str, text: str) -> None:
        """Keep the newest messages. Source numbers start again every turn, so they go."""
        content = _SOURCE_NUMBERS.sub("", text) if role == "assistant" else text
        self.history = [*self.history, {"role": role, "content": content}][-HISTORY_MESSAGES:]


class SessionStore:
    """Maps the random token in the cookie to a session."""

    def __init__(self, max_sessions: int = 1000) -> None:
        self._max = max_sessions
        self._sessions: OrderedDict[str, Session] = OrderedDict()
        self._lock = Lock()

    def create(self, customer_id: int) -> str:
        token = secrets.token_urlsafe(32)
        with self._lock:
            self._sessions[token] = Session(customer_id)
            while len(self._sessions) > self._max:
                self._sessions.popitem(last=False)
        return token

    def get(self, token: str | None) -> Session | None:
        with self._lock:
            if token is None or token not in self._sessions:
                return None
            self._sessions.move_to_end(token)
            return self._sessions[token]

    def drop(self, token: str | None) -> None:
        with self._lock:
            self._sessions.pop(token or "", None)
