"""Split sections into chunks the embedding model can read whole.

The model ignores everything past its token limit without an error, so an
oversized chunk would be stored but never found by its second half.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable

from support_agent.schemas import Chunk, Section

CountTokens = Callable[[str], int]


def chunk_sections(
    sections: Iterable[Section],
    *,
    count_tokens: CountTokens,
    max_tokens: int,
    overlap_tokens: int,
) -> list[Chunk]:
    """Chunk each section on its own, so one chunk never mixes two topics."""
    chunks: list[Chunk] = []
    positions: dict[str, int] = {}
    for section in sections:
        header = f"{section.doc_title} > {section.title}\n"
        room = max_tokens - count_tokens(header)
        if room <= overlap_tokens:
            raise ValueError(f"The title of {section.key!r} leaves no room for text")
        for body in _split(section.text, count_tokens, room, overlap_tokens):
            position = positions.get(section.doc, 0)
            positions[section.doc] = position + 1
            chunks.append(
                Chunk(
                    doc=section.doc,
                    section_title=section.title,
                    category=section.category,
                    url=section.url,
                    position=position,
                    text=header + body,
                )
            )
    return chunks


def _split(text: str, count_tokens: CountTokens, limit: int, overlap: int) -> list[str]:
    """Pack whole sentences into pieces of at most `limit` tokens."""
    if count_tokens(text) <= limit:
        return [text]

    pieces: list[str] = []
    current: list[str] = []
    for unit in _units(text, count_tokens, limit):
        if current and count_tokens("".join([*current, unit])) > limit:
            pieces.append("".join(current).strip())
            current = _tail(current, count_tokens, overlap)
            # The repeated part must not push the next sentence over the limit.
            while current and count_tokens("".join([*current, unit])) > limit:
                current.pop(0)
        current.append(unit)
    pieces.append("".join(current).strip())
    return pieces


def _units(text: str, count_tokens: CountTokens, limit: int) -> list[str]:
    """Sentences and list lines, each keeping the space or newline after it."""
    units: list[str] = []
    for line in text.splitlines(keepends=True):
        is_list_item = re.match(r"(-|\d+\.) ", line)
        sentences = [line] if is_list_item else re.findall(r".+?(?:[.!?]\s+|$)", line, re.S)
        for sentence in sentences:
            if count_tokens(sentence) <= limit:
                units.append(sentence)
            else:
                units += _split_words(sentence, count_tokens, limit)
    return units


def _split_words(sentence: str, count_tokens: CountTokens, limit: int) -> list[str]:
    parts: list[str] = []
    current = ""
    for word in re.findall(r"\S+\s*", sentence):
        if current and count_tokens(current + word) > limit:
            parts.append(current)
            current = ""
        current += word
    return [*parts, current]


def _tail(units: list[str], count_tokens: CountTokens, overlap: int) -> list[str]:
    """The last whole sentences that fit in the overlap."""
    tail: list[str] = []
    for unit in reversed(units):
        if count_tokens("".join([unit, *tail])) > overlap:
            break
        tail.insert(0, unit)
    return tail
