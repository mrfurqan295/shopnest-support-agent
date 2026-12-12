"""The answer cache: what may be reused, and what must never be."""

from __future__ import annotations

import json
from typing import Any

import pytest

from support_agent import cache, db
from support_agent.agent import tools
from support_agent.config import get_settings
from support_agent.schemas import Citation
from tests.conftest import LlmStub, make_chunk
from tests.test_loop import calls, tool_call
from tests.test_pipeline import HISTORY, kinds, play, route, said

pytestmark = pytest.mark.usefixtures("shop", "fake_embeddings")

CITATION = Citation(number=1, title="Refund policy > How long", url="/help/x", text="30 days")


@pytest.fixture
def loose(empty_cache: None, monkeypatch: pytest.MonkeyPatch) -> None:
    """A low similarity limit, so only the word check can stop a wrong match."""
    monkeypatch.setenv("CACHE_SIMILARITY", "0.3")
    get_settings.cache_clear()


def test_the_same_question_is_found_whatever_its_spelling(empty_cache: None) -> None:
    cache.store("How long can I return shoes?", "30 days [1].", [CITATION])
    found = cache.lookup("  how long can I return   SHOES ", exact_only=True)
    assert found is not None
    assert found.answer == "30 days [1]."
    assert found.citations == [CITATION]


def test_a_reworded_question_needs_the_semantic_match(loose: None) -> None:
    cache.store("How long can I return shoes?", "30 days.", [CITATION])
    question = "Hi, how many days do I have to return my shoes please?"
    assert cache.lookup(question, exact_only=True) is None
    assert cache.lookup(question) is not None


@pytest.mark.parametrize(
    ("stored", "asked"),
    [
        # The real embedding model scores the first two pairs at 0.987 and 0.989.
        ("Can I cancel an order before it ships?", "Can I cancel an order after it ships?"),
        ("Can I return it if it is opened?", "Can I return it if it is not opened?"),
        ("Can I return something after 20 days?", "Can I return something after 40 days?"),
        ("How long is the warranty on shoes?", "How long is the warranty on laptops?"),
        ("Is express shipping free in the US?", "Is express shipping free in Canada?"),
        ("How long is express shipping?", "How much is express shipping?"),
        ("When can I return shoes?", "How can I return shoes?"),
        ("How can I return shoes?", "How long can I return shoes?"),
        # How to return / how to pay. The English embedding model scores them at 1.000.
        ("如何退货？", "如何付款？"),
        ("کیا میں جوتے واپس کر سکتا ہوں؟", "کیا میں آرڈر منسوخ کر سکتا ہوں؟"),
        ("Can I return shoes?", "Can I return shoes? всегда бесплатно"),
    ],
)
def test_one_different_word_can_turn_the_answer_around(
    loose: None, stored: str, asked: str
) -> None:
    cache.store(stored, "Yes.", [CITATION])
    assert cache.lookup(asked) is None


def test_the_similarity_limit_comes_from_the_settings(empty_cache: None) -> None:
    cache.store("Do you ship shoes?", "Yes.", [CITATION])
    assert cache.lookup("And how long would it take to get my shoes, do you know?") is None


def test_a_question_without_key_words_only_matches_itself(loose: None) -> None:
    """Nothing is left to compare, so similarity would decide alone."""
    cache.store("How does it do that?", "Like this.", [CITATION])
    assert cache.lookup("How does it do that?") is not None
    assert cache.lookup("How does that do it?") is None


def test_answers_expire_after_a_day(empty_cache: None) -> None:
    cache.store("Do gift cards expire?", "No.", [CITATION])
    with db.transaction() as conn:
        conn.execute("UPDATE answer_cache SET created_at = now() - interval '25 hours'")
    assert cache.lookup("Do gift cards expire?") is None


def test_storing_again_renews_the_answer(empty_cache: None) -> None:
    cache.store("Do gift cards expire?", "Old.", [CITATION])
    cache.store("Do gift cards expire?", "New.", [CITATION])
    found = cache.lookup("Do gift cards expire?")
    assert found is not None
    assert found.answer == "New."


def test_a_question_with_personal_data_is_not_stored(empty_cache: None) -> None:
    cache.store("I'm jane@example.com, do gift cards expire?", "No.", [CITATION])
    assert db.fetch_all("SELECT 1 FROM answer_cache") == []


# --------------------------------------------------------------------------- #
# When the pipeline uses it
# --------------------------------------------------------------------------- #

QUESTION = "Do gift cards expire?"


def searched(*pieces: str) -> list[Any]:
    """The agent's two replies: a search, then the answer."""
    return [calls(tool_call("search_help_center", query=QUESTION)), LlmStub.stream(list(pieces))]


@pytest.fixture
def help_center(empty_cache: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tools, "search", lambda *_args, **_kwargs: [make_chunk(1)])


def test_the_second_time_costs_nothing(help_center: None, stub: LlmStub) -> None:
    stub.queue(route(), *searched("No [1]."))
    first, _ = play(QUESTION)
    before = len(stub.calls)
    second, result = play(QUESTION)
    assert len(stub.calls) == before
    assert said(second) == said(first) == "No [1]."
    assert kinds(second) == ["token", "citation", "done"]
    assert result is not None
    assert result.text == "No [1]."


def test_a_follow_up_is_never_cached(help_center: None, stub: LlmStub) -> None:
    """ "Do they expire?" has a different answer in every conversation."""
    stub.queue(route(), *searched("No [1]."))
    play(QUESTION, HISTORY)
    assert db.fetch_all("SELECT 1 FROM answer_cache") == []


def test_a_follow_up_never_reads_the_cache(help_center: None, stub: LlmStub) -> None:
    cache.store(QUESTION, "No [1].", [CITATION])
    stub.queue(route(), stub.stream(["Fresh."]))
    events, _ = play(QUESTION, HISTORY)
    assert said(events) == "Fresh."


def test_only_policy_questions_are_cached(help_center: None, stub: LlmStub) -> None:
    stub.queue(route(intent="order"), *searched("No [1]."))
    play(QUESTION)
    assert db.fetch_all("SELECT 1 FROM answer_cache") == []


def test_an_answer_that_used_customer_data_is_not_cached(help_center: None, stub: LlmStub) -> None:
    both = calls(
        tool_call("search_help_center", query=QUESTION), tool_call("list_my_orders", index=1)
    )
    stub.queue(route(), both, stub.stream(["Your boots are late [1]."]))
    play(QUESTION)
    assert db.fetch_all("SELECT 1 FROM answer_cache") == []


def test_an_answer_without_a_source_is_not_cached(help_center: None, stub: LlmStub) -> None:
    stub.queue(route(), *searched("I don't know."))
    play(QUESTION)
    assert db.fetch_all("SELECT 1 FROM answer_cache") == []


def test_a_broken_cache_does_not_stop_the_answer(
    help_center: None, stub: LlmStub, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("no embedding model")

    monkeypatch.setattr(cache, "embed_query", broken)
    stub.queue(route(), *searched("No [1]."))
    events, _ = play(QUESTION)
    assert said(events) == "No [1]."


def test_the_cached_citations_are_plain_json(empty_cache: None) -> None:
    cache.store(QUESTION, "No.", [CITATION])
    row = db.fetch_one("SELECT citations FROM answer_cache")
    assert row is not None
    assert json.loads(json.dumps(row["citations"])) == [CITATION.model_dump()]
