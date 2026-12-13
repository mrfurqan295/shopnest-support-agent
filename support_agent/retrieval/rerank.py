"""Rerank candidates with a cross-encoder, which reads query and chunk together."""

from __future__ import annotations

from collections.abc import Sequence
from functools import cache

from fastembed.rerank.cross_encoder import TextCrossEncoder

from support_agent.config import get_settings
from support_agent.embeddings import load_model
from support_agent.schemas import CatalogItem, RetrievedChunk


@cache
def get_model() -> TextCrossEncoder:
    return load_model(TextCrossEncoder, get_settings().rerank_model)


def rerank[T: (RetrievedChunk, CatalogItem)](
    query: str, chunks: Sequence[T], *, top_k: int
) -> list[T]:
    """The best `top_k` chunks. Scores are raw logits: negative is normal."""
    if not chunks:
        return []
    scores = get_model().rerank(query, [chunk.text for chunk in chunks])
    scored = [
        chunk.model_copy(update={"score": float(score)})
        for chunk, score in zip(chunks, scores, strict=True)
    ]
    return sorted(scored, key=lambda chunk: chunk.score, reverse=True)[:top_k]
