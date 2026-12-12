"""One entry point for help-center search. RETRIEVAL_MODE picks the steps."""

from __future__ import annotations

from collections.abc import Sequence

from support_agent.config import RetrievalMode, get_settings
from support_agent.llm import Message
from support_agent.observability import span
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

    with span("retrieve", kind="retriever", input=query, metadata={"mode": mode}) as step:
        found = _retrieve(query, mode, category)
        step.update(output=_scores(found))
    if mode in ("vector", "keyword", "hybrid"):
        return found

    with span("rerank", input=query) as step:
        best = rerank(query, found, top_k=settings.top_k)
        step.update(output=_scores(best))
    return [chunk for chunk in best if chunk.score >= settings.min_rerank_score]


def _retrieve(query: str, mode: RetrievalMode, category: str | None) -> list[RetrievedChunk]:
    """The results of one search, or the candidates for the reranker."""
    settings = get_settings()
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
    return fused[: settings.top_k if mode == "hybrid" else settings.rerank_candidates]


def _scores(chunks: Sequence[RetrievedChunk]) -> list[str]:
    """Section names with scores: enough to see which step lost the right one."""
    return [f"{chunk.key} ({chunk.score:.3f})" for chunk in chunks]
