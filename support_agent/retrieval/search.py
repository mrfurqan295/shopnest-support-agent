"""One entry point for help-center search. RETRIEVAL_MODE picks the steps."""

from __future__ import annotations

from collections.abc import Sequence

from support_agent.config import RetrievalMode, get_settings
from support_agent.llm import Message
from support_agent.retrieval import keyword, vector
from support_agent.retrieval.hybrid import fuse
from support_agent.retrieval.query_rewrite import rewrite
from support_agent.retrieval.rerank import rerank
from support_agent.schemas import RetrievedChunk


def search(
    query: str,
    *,
    mode: RetrievalMode | None = None,
    category: str | None = None,
    history: Sequence[Message] | None = None,
) -> list[RetrievedChunk]:
    """The best TOP_K chunks for `query`, best first."""
    if not query.strip():
        return []
    settings = get_settings()
    mode = mode or settings.retrieval_mode
    if mode == "hybrid_rerank_rewrite" and history:
        query = rewrite(query, history)

    if mode == "vector":
        return vector.search(query, limit=settings.top_k, category=category)
    if mode == "keyword":
        return keyword.search(query, limit=settings.top_k, category=category)

    limit = settings.candidates_per_retriever
    fused = fuse(
        [
            vector.search(query, limit=limit, category=category),
            keyword.search(query, limit=limit, category=category),
        ]
    )
    if mode == "hybrid":
        return fused[: settings.top_k]
    best = rerank(query, fused[: settings.rerank_candidates], top_k=settings.top_k)
    return [chunk for chunk in best if chunk.score >= settings.min_rerank_score]
