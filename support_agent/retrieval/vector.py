"""Search by meaning: cosine similarity in pgvector."""

from __future__ import annotations

from support_agent import db
from support_agent.embeddings import embed_query
from support_agent.schemas import RetrievedChunk

# No vector index: with about 100 chunks an exact scan is instant, and unlike
# an approximate index it never misses a match.
_SQL = """
SELECT id, doc, section_title, category, url, text,
       1 - (embedding <=> %(embedding)s) AS score
FROM help_chunks
WHERE %(category)s::text IS NULL OR category = %(category)s
ORDER BY embedding <=> %(embedding)s, id
LIMIT %(limit)s
"""


def search(query: str, *, limit: int, category: str | None = None) -> list[RetrievedChunk]:
    params = {"embedding": embed_query(query), "category": category, "limit": limit}
    return [RetrievedChunk(**row) for row in db.fetch_all(_SQL, params)]
