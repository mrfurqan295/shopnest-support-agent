"""Merge rankings with Reciprocal Rank Fusion."""

from __future__ import annotations

from collections.abc import Sequence

from support_agent.schemas import CatalogItem, RetrievedChunk

# The usual RRF constant. It keeps one first place from outweighing a chunk
# that several lists agree on.
RRF_K = 60


def fuse[T: (RetrievedChunk, CatalogItem)](
    rankings: Sequence[Sequence[T]], *, k: int = RRF_K
) -> list[T]:
    """Score each chunk or product by the sum of 1 / (k + rank) over the lists it appears in.

    Only ranks count, because cosine similarity and keyword scores are on
    different scales and can't be added.
    """
    scores: dict[int, float] = {}
    chunks: dict[int, T] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            scores[chunk.id] = scores.get(chunk.id, 0.0) + 1 / (k + rank)
            chunks.setdefault(chunk.id, chunk)
    order = sorted(scores, key=lambda chunk_id: scores[chunk_id], reverse=True)
    return [chunks[chunk_id].model_copy(update={"score": scores[chunk_id]}) for chunk_id in order]
