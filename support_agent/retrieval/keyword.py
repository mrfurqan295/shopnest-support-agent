"""Search by words: Postgres full-text search."""

from __future__ import annotations

from support_agent import db
from support_agent.schemas import RetrievedChunk

# plainto_tsquery joins words with AND, so a whole question would match only a
# chunk that contains every word. With OR, ranking decides which match is best.
_SQL = """
WITH q AS (
    SELECT replace(plainto_tsquery('english', %(query)s)::text, '&', '|')::tsquery AS query
)
SELECT id, doc, section_title, category, url, text,
       ts_rank_cd(search_text, q.query) AS score
FROM help_chunks, q
WHERE search_text @@ q.query
  AND (%(category)s::text IS NULL OR category = %(category)s)
ORDER BY score DESC, id
LIMIT %(limit)s
"""


def search(query: str, *, limit: int, category: str | None = None) -> list[RetrievedChunk]:
    params = {"query": query, "category": category, "limit": limit}
    return [RetrievedChunk(**row) for row in db.fetch_all(_SQL, params)]
