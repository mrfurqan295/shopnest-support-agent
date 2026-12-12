"""Chunks stay inside the embedding model's window and keep their context."""

from __future__ import annotations

import pytest

from support_agent.ingest.chunking import chunk_sections
from support_agent.schemas import Chunk, Section


def _words(text: str) -> int:
    return len(text.split())


def _section(text: str, title: str = "How long you have") -> Section:
    return Section(
        doc="refund-policy",
        doc_title="Refund policy",
        title=title,
        category="returns",
        url="/help/refund-policy",
        text=text,
    )


def _chunk(*sections: Section, size: int = 30, overlap: int = 8) -> list[Chunk]:
    return chunk_sections(sections, count_tokens=_words, max_tokens=size, overlap_tokens=overlap)


def _sentences(count: int) -> str:
    return " ".join(f"Sentence number {n} has six words." for n in range(count))


def test_a_short_section_stays_whole_and_starts_with_its_titles() -> None:
    (chunk,) = _chunk(_section("You have 30 days."))
    assert chunk.text == "Refund policy > How long you have\nYou have 30 days."
    assert (chunk.doc, chunk.section_title) == ("refund-policy", "How long you have")
    assert (chunk.category, chunk.url) == ("returns", "/help/refund-policy")


def test_sections_are_never_mixed() -> None:
    chunks = _chunk(_section("First.", "A"), _section("Second.", "B"))
    assert [chunk.section_title for chunk in chunks] == ["A", "B"]


def test_no_chunk_is_over_the_limit_and_every_one_has_the_titles() -> None:
    chunks = _chunk(_section(_sentences(20)))
    assert len(chunks) > 1
    for chunk in chunks:
        assert _words(chunk.text) <= 30
        assert chunk.text.startswith("Refund policy > How long you have\n")


def test_nothing_is_lost() -> None:
    joined = " ".join(chunk.text for chunk in _chunk(_section(_sentences(20))))
    for n in range(20):
        assert f"Sentence number {n} has six words." in joined


def test_neighbouring_chunks_overlap_by_whole_sentences() -> None:
    first, second, *_ = _chunk(_section(_sentences(20)))
    last_sentence = first.text.split("\n", 1)[1].split(". ")[-1]
    assert second.text.split("\n", 1)[1].startswith(last_sentence)


def test_table_rows_are_not_cut_in_half() -> None:
    rows = "\n".join(f"- Method: M{n}; Price: ${n}.99; Time: {n} days" for n in range(12))
    for chunk in _chunk(_section(rows)):
        for line in chunk.text.split("\n")[1:]:
            assert line.startswith("- Method:") and line.endswith("days")


def test_a_sentence_longer_than_the_limit_is_split_by_words() -> None:
    chunks = _chunk(_section(" ".join(f"w{n}" for n in range(100))))
    assert all(_words(chunk.text) <= 30 for chunk in chunks)
    joined = " ".join(chunk.text for chunk in chunks)
    assert all(f"w{n}" in joined.split() for n in range(100))


def test_positions_count_up_within_a_document() -> None:
    chunks = _chunk(_section(_sentences(20), "A"), _section("Short.", "B"))
    assert [chunk.position for chunk in chunks] == list(range(len(chunks)))


def test_a_title_that_fills_the_whole_chunk_is_rejected() -> None:
    with pytest.raises(ValueError, match="leaves no room"):
        _chunk(_section("Text.", "word " * 40))
