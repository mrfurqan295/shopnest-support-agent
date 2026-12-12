"""Local embedding model (ONNX, no PyTorch)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import cache

import numpy as np
from fastembed import TextEmbedding

from support_agent.config import get_settings


def load_model[M](factory: Callable[..., M], name: str) -> M:
    """Load a fastembed model from disk, downloading it only the first time.

    Without local_files_only the library asks the model hub on every start,
    which is slow and fails offline.
    """
    cache_dir = str(get_settings().model_cache_dir)
    try:
        return factory(name, cache_dir=cache_dir, local_files_only=True)
    except ValueError:
        return factory(name, cache_dir=cache_dir)


@cache
def get_model() -> TextEmbedding:
    return load_model(TextEmbedding, get_settings().embedding_model)


def embed_passages(texts: Sequence[str]) -> list[np.ndarray]:
    return list(get_model().passage_embed(texts))


def embed_query(text: str) -> np.ndarray:
    return next(iter(get_model().query_embed(text)))


def count_tokens(text: str) -> int:
    """Tokens as the embedding model counts them. Never more than its limit."""
    return get_model().token_count(text)
