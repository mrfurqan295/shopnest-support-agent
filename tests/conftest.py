"""Shared fixtures.

Unit tests never touch the network: LlmStub replaces the client. Database tests
use the `database` fixture, which runs against a separate `shopnest_test`.
"""

from __future__ import annotations

import os
import re
import time
import zlib
from collections.abc import Iterator, Sequence
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import psycopg
import pytest
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from data.seed.generate_data import Dataset, build_dataset, load
from support_agent import config, db, embeddings, llm, observability
from support_agent.retrieval import rerank
from support_agent.schemas import RetrievedChunk

TEST_DATABASE_URL = os.environ.get(
    "TEST_DATABASE_URL", "postgresql://shop:shop@127.0.0.1:5432/shopnest_test"
)
SEED_DATE = date(2026, 12, 12)


class _TimeWithoutSleeping:
    """The real time module with sleep removed, so retry backoff is instant."""

    @staticmethod
    def sleep(_seconds: float) -> None:
        return None

    def __getattr__(self, name: str) -> Any:
        return getattr(time, name)


def _no_real_model(*_args: Any, **_kwargs: Any) -> None:
    # pytest.fail isn't an Exception, so code that survives errors can't hide it.
    pytest.fail("A test tried to load a real model. Use the fake_embeddings fixture.")


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """A throwaway data dir and known settings; the developer's .env is never read."""
    monkeypatch.setitem(config.Settings.model_config, "env_file", None)
    for name in config.Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("LLM_API_KEY", "not-a-real-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("BUDGET_WARN_USD", "1.50")
    monkeypatch.setenv("BUDGET_LIMIT_USD", "2.00")

    config.get_settings.cache_clear()
    llm.get_client.cache_clear()
    observability.get_client.cache_clear()
    llm._REJECTED_PARAMS.clear()
    llm._WARNED_UNPRICED.clear()
    monkeypatch.setattr(llm, "time", _TimeWithoutSleeping())
    for module, name in ((embeddings, "TextEmbedding"), (rerank, "TextCrossEncoder")):
        module.get_model.cache_clear()
        monkeypatch.setattr(module, name, _no_real_model)
    yield
    config.get_settings.cache_clear()


class LlmStub:
    """Stands in for openai.OpenAI: returns queued replies and records the calls."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.calls: list[dict[str, Any]] = []
        self._replies: list[Any] = []
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=self._create))
        )
        monkeypatch.setattr(llm, "get_client", lambda: client)

    def queue(self, *replies: Any) -> LlmStub:
        """Queue replies. An Exception in the queue is raised instead."""
        self._replies.extend(replies)
        return self

    def _create(self, **params: Any) -> Any:
        # Copy the messages: callers append to the same list between calls.
        self.calls.append({**params, "messages": list(params["messages"])})
        if not self._replies:
            raise AssertionError("the fake client ran out of queued replies")
        reply = self._replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    @staticmethod
    def reply(
        content: str,
        *,
        prompt_tokens: int = 100,
        completion_tokens: int = 20,
        with_usage: bool = True,
    ) -> SimpleNamespace:
        """A non-streaming response."""
        usage = SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=usage if with_usage else None,
        )

    @staticmethod
    def stream(
        pieces: list[str] | None = None,
        *,
        tool_pieces: list[tuple[int, str | None, str | None, str | None]] | None = None,
        finish_reason: str = "stop",
        prompt_tokens: int = 100,
        completion_tokens: int = 20,
        with_usage: bool = True,
    ) -> Iterator[SimpleNamespace]:
        """A streamed response, shaped like the real API.

        `tool_pieces` are (index, id, name, arguments) fragments. The API sends
        the id and name once, then the arguments a few characters at a time.
        """

        def chunk(finish: str | None = None, **delta: Any) -> SimpleNamespace:
            fields = {"content": None, "tool_calls": None, **delta}
            choice = SimpleNamespace(delta=SimpleNamespace(**fields), finish_reason=finish)
            return SimpleNamespace(choices=[choice], usage=None)

        for piece in pieces or []:
            yield chunk(content=piece)
        for index, call_id, name, arguments in tool_pieces or []:
            function = SimpleNamespace(name=name, arguments=arguments)
            yield chunk(tool_calls=[SimpleNamespace(index=index, id=call_id, function=function)])
        yield chunk(finish=finish_reason)
        if with_usage:
            usage = SimpleNamespace(
                prompt_tokens=prompt_tokens, completion_tokens=completion_tokens
            )
            yield SimpleNamespace(choices=[], usage=usage)


@pytest.fixture
def stub(monkeypatch: pytest.MonkeyPatch) -> LlmStub:
    return LlmStub(monkeypatch)


def make_chunk(chunk_id: int, *, score: float = 0.5) -> RetrievedChunk:
    return RetrievedChunk(
        id=chunk_id,
        doc=f"doc-{chunk_id}",
        section_title="Section",
        category="returns",
        url=f"/help/doc-{chunk_id}",
        text=f"text of chunk {chunk_id}",
        score=score,
    )


def _fake_embedding(text: str) -> np.ndarray:
    """A hashed bag of words: texts that share words get similar vectors."""
    vector = np.zeros(384, dtype=np.float32)
    vector[0] = 0.01
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        vector[zlib.crc32(word.encode()) % 384] += 1.0
    return vector / np.linalg.norm(vector)


@pytest.fixture
def fake_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the embedding model, so nothing is downloaded or loaded."""

    class FakeModel:
        def passage_embed(self, texts: Sequence[str]) -> Iterator[np.ndarray]:
            return (_fake_embedding(text) for text in texts)

        def query_embed(self, text: str) -> Iterator[np.ndarray]:
            return iter([_fake_embedding(text)])

        def token_count(self, text: str) -> int:
            return len(text.split())

    model = FakeModel()
    monkeypatch.setattr(embeddings, "get_model", lambda: model)


@pytest.fixture(scope="session")
def test_database() -> str:
    """Create shopnest_test if needed. Skips without Postgres, but fails in CI."""
    name = conninfo_to_dict(TEST_DATABASE_URL)["dbname"]
    # These tests empty tables, so refuse to run against anything else.
    assert str(name).endswith("_test"), "TEST_DATABASE_URL must name a *_test database"
    try:
        server = make_conninfo(TEST_DATABASE_URL, dbname="postgres", connect_timeout=3)
        with psycopg.connect(server, autocommit=True) as conn:
            exists = conn.execute(
                "SELECT 1 FROM pg_database WHERE datname = %s", (name,)
            ).fetchone()
            if not exists:
                conn.execute(
                    psycopg.sql.SQL("CREATE DATABASE {}").format(psycopg.sql.Identifier(str(name)))
                )
    except psycopg.OperationalError:
        if os.environ.get("CI"):
            raise
        pytest.skip("Postgres is not running: docker compose up -d db")
    return TEST_DATABASE_URL


@pytest.fixture
def database(
    test_database: str, isolated_settings: None, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """Point the app at the test database for one test."""
    monkeypatch.setenv("DATABASE_URL", test_database)
    config.get_settings.cache_clear()
    db.apply_schema()
    yield
    db.close_pool()


@pytest.fixture(scope="session")
def dataset() -> Dataset:
    return build_dataset(SEED_DATE)


@pytest.fixture
def shop(database: None, dataset: Dataset) -> Dataset:
    """The test database with the fake data, as if it had just been loaded."""
    if not _reset(dataset):
        load(dataset)
    return dataset


@pytest.fixture
def empty_cache(database: None) -> None:
    with db.transaction() as conn:
        conn.execute("DELETE FROM answer_cache")


def _reset(dataset: Dataset) -> bool:
    """Undo what a test changed. Returns False if the data isn't there yet.

    Loading 19,000 tracking rows for every test took most of the test time. The
    app only ever changes the tables below.
    """
    expected = {order.id: order.status for order in dataset.orders}
    with db.transaction() as conn:
        meta = conn.execute("SELECT value FROM store_meta WHERE key = 'loaded_by_tests'").fetchone()
        if meta is None or meta["value"] != dataset.today.isoformat():
            conn.execute(
                "INSERT INTO store_meta (key, value) VALUES ('loaded_by_tests', %s) "
                "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
                (dataset.today.isoformat(),),
            )
            return False
        found = conn.execute("SELECT id, status FROM orders").fetchall()
        if {row["id"] for row in found} != set(expected):
            return False
        for row in found:
            if row["status"] != expected[row["id"]]:
                conn.execute(
                    "UPDATE orders SET status = %s WHERE id = %s", (expected[row["id"]], row["id"])
                )
        refunded = [refund.order_id for refund in dataset.refunds]
        conn.execute("DELETE FROM refunds WHERE order_id <> ALL(%s)", (refunded,))
        conn.execute("DELETE FROM pending_actions")
        conn.execute("DELETE FROM tickets")
        conn.execute(
            "UPDATE store_meta SET value = %s WHERE key = 'store_today'",
            (dataset.today.isoformat(),),
        )
    return True
