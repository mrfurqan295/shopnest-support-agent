"""Building the index and searching it in a real Postgres, with a fake embedder."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from support_agent import db
from support_agent.ingest.build_index import build_index
from support_agent.retrieval import keyword, vector
from support_agent.schemas import RetrievedChunk


@pytest.fixture
def index(database: None, fake_embeddings: None) -> int:
    return build_index()


def test_every_page_is_indexed(index: int) -> None:
    row = db.fetch_one("SELECT count(*) AS chunks, count(DISTINCT doc) AS docs FROM help_chunks")
    assert row == {"chunks": index, "docs": 20}


def test_rebuilding_replaces_the_index_and_empties_the_cache(index: int) -> None:
    """A cached answer may quote text that has just changed."""
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO answer_cache (question, embedding, answer, citations) "
            "SELECT 'q', embedding, 'a', '[]' FROM help_chunks LIMIT 1"
        )
    assert build_index() == index
    assert db.fetch_one("SELECT count(*) AS n FROM help_chunks") == {"n": index}
    assert db.fetch_one("SELECT count(*) AS n FROM answer_cache") == {"n": 0}


def test_keyword_search_finds_an_exact_term(index: int) -> None:
    keys = [chunk.key for chunk in keyword.search("PO boxes", limit=3)]
    assert keys[0] == "shipping-options#Where we ship"


def test_keyword_search_handles_a_whole_question(index: int) -> None:
    """With AND between the words, this question would match nothing.

    The right chunk isn't first: Postgres doesn't weigh rare words higher, so "tell"
    in a title beats "cryptocurrency" in a text. Fusion and reranking sort that out.
    """
    chunks = keyword.search("Hi, can you tell me if I could pay with cryptocurrency?", limit=3)
    assert "payment-methods#What we accept" in [chunk.key for chunk in chunks]


@pytest.mark.parametrize(
    "query", ["the of and", "!!! & | :*", "it's ('quoted') & <-> !x", "zzzqqq"]
)
def test_odd_queries_do_not_break_keyword_search(index: int, query: str) -> None:
    assert isinstance(keyword.search(query, limit=3), list)


def test_vector_search_returns_the_closest_first(index: int) -> None:
    chunks = vector.search("swollen or leaking battery", limit=5)
    assert chunks[0].key == "electronics-returns#Batteries"
    scores = [chunk.score for chunk in chunks]
    assert scores == sorted(scores, reverse=True)
    assert scores[0] <= 1


@pytest.mark.parametrize("search", [vector.search, keyword.search])
def test_the_category_filter(index: int, search: Callable[..., list[RetrievedChunk]]) -> None:
    chunks = search("refund", limit=20, category="payments")
    assert chunks
    assert {chunk.category for chunk in chunks} == {"payments"}


def test_both_searches_respect_the_limit(index: int) -> None:
    assert len(vector.search("refund", limit=2)) == 2
    assert len(keyword.search("refund", limit=2)) == 2
