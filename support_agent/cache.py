"""Reuses answers to general questions about the store.

Two questions match when their embeddings are close AND no important word differs.
Similarity alone is not enough: "Can I cancel before it ships?" and "... after it
ships?" score 0.987, higher than many pairs that do mean the same.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence

from psycopg.types.json import Jsonb
from pydantic import BaseModel

from support_agent import db
from support_agent.config import get_settings
from support_agent.embeddings import embed_query
from support_agent.guardrails.pii import redact
from support_agent.observability import span
from support_agent.schemas import Citation

logger = logging.getLogger(__name__)

EXPIRES_AFTER_HOURS = 24

# Words that may differ between two questions with the same answer. Anything that
# isn't listed here (before, not, 20, shoes, Canada, when, much) makes them different.
_FILLER = """
    a an the i me my mine we us our you your it its this that these those there they them
    is are am be was do does did can could will would shall should may might have has had get
    how what which to for of on in at with and or so if
    hi hello hey please thank thanks tell know want need like wonder wondering ask question
    ever just exactly actually really about store shop shopnest
"""
_HARMLESS = frozenset(_FILLER.split())
_HOW_LONG = re.compile(r"\bhow (?:many days|much time)\b")

_EXACT = """
SELECT question, answer, citations FROM answer_cache
WHERE question = %(question)s AND created_at > now() - make_interval(hours => %(hours)s)
"""

_SIMILAR = """
SELECT question, answer, citations FROM answer_cache
WHERE created_at > now() - make_interval(hours => %(hours)s)
  AND 1 - (embedding <=> %(embedding)s) >= %(similarity)s
ORDER BY embedding <=> %(embedding)s
LIMIT 5
"""

_STORE = """
INSERT INTO answer_cache (question, embedding, answer, citations)
VALUES (%s, %s, %s, %s)
ON CONFLICT (question) DO UPDATE
SET answer = EXCLUDED.answer, citations = EXCLUDED.citations, created_at = now()
"""


class CachedAnswer(BaseModel):
    answer: str
    citations: list[Citation]


def lookup(question: str, *, exact_only: bool = False) -> CachedAnswer | None:
    """A stored answer to the same question. A broken cache counts as a miss."""
    with span("cache", input=question, metadata={"exact_only": exact_only}) as step:
        found = _find(_normalize(question), exact_only=exact_only)
        step.update(output="hit" if found else "miss")
    return found


def _find(normalized: str, *, exact_only: bool) -> CachedAnswer | None:
    try:
        params = {"question": normalized, "hours": EXPIRES_AFTER_HOURS}
        rows = db.fetch_all(_EXACT, params)
        if not rows and not exact_only:
            params |= {
                "embedding": embed_query(normalized),
                "similarity": get_settings().cache_similarity,
            }
            rows = [
                row
                for row in db.fetch_all(_SIMILAR, params)
                if _same_key_words(row["question"], normalized)
            ]
    except Exception as exc:
        logger.warning("The answer cache could not be read: %s", type(exc).__name__)
        return None
    return CachedAnswer(**rows[0]) if rows else None


def store(question: str, answer: str, citations: Sequence[Citation]) -> None:
    """Keep an answer for a day, unless the question holds personal data."""
    normalized = _normalize(question)
    if redact(question) != question:
        return
    try:
        rows = Jsonb([citation.model_dump() for citation in citations])
        with db.transaction() as conn:
            conn.execute(_STORE, (normalized, embed_query(normalized), answer, rows))
    except Exception as exc:
        logger.warning("The answer could not be cached: %s", type(exc).__name__)


def _normalize(question: str) -> str:
    return " ".join(question.lower().split()).rstrip(" ?!.")


def _same_key_words(stored: str, asked: str) -> bool:
    words = _key_words(asked)
    return bool(words) and words == _key_words(stored)


def _key_words(question: str) -> set[str]:
    """The words that carry the meaning, without plural endings.

    In every alphabet: the embedding model only knows English and scores two
    unrelated Chinese questions at 1.000, so here the words decide.
    """
    question = _HOW_LONG.sub("how long", question)
    words = set(re.findall(r"\w+", question)) - _HARMLESS
    return {word.removesuffix("s") for word in words}
