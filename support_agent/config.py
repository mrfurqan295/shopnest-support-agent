"""Settings read from .env, plus the price table used to estimate call costs."""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import Literal, NamedTuple

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

RetrievalMode = Literal["vector", "keyword", "hybrid", "hybrid_rerank", "hybrid_rerank_rewrite"]


class ModelPrice(NamedTuple):
    """USD per 1,000,000 tokens."""

    input_per_m: float
    output_per_m: float


# Check https://openai.com/api/pricing before editing. A model that is missing
# here (free tiers, local models) costs 0.0 and logs a warning once.
MODEL_PRICES: dict[str, ModelPrice] = {
    "gpt-4o-mini": ModelPrice(0.15, 0.60),
    "gpt-5-nano": ModelPrice(0.05, 0.40),
    "gpt-5-mini": ModelPrice(0.25, 2.00),
}

# Prices a run on a free provider as if it had used the default paid model.
REFERENCE_MODEL = "gpt-4o-mini"


def get_price(model: str) -> ModelPrice | None:
    return MODEL_PRICES.get(model)


class Settings(BaseSettings):
    """Every setting in .env.example, with the same defaults."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    llm_base_url: str = "https://api.openai.com/v1"
    # SecretStr keeps the value out of repr(), logs and tracebacks.
    llm_api_key: SecretStr = SecretStr("")
    llm_model: str = "gpt-4o-mini"
    judge_model: str = ""

    budget_warn_usd: float = Field(default=0.80, ge=0)
    budget_limit_usd: float = Field(default=1.20, ge=0)

    # For hosts that clear the disk on every restart, and the usage log with it.
    usage_in_database: bool = False

    # Secret because a hosted database URL contains its password.
    # 127.0.0.1, because Windows tries "localhost" over IPv6 first and loses 2 seconds.
    database_url: SecretStr = SecretStr("postgresql://shop:shop@127.0.0.1:5432/shopnest")

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    retrieval_mode: RetrievalMode = "hybrid_rerank_rewrite"
    # The embedding model reads 256 tokens and ignores the rest without an error.
    chunk_size_tokens: int = Field(default=220, ge=50, le=256)
    chunk_overlap_tokens: int = Field(default=35, ge=0)
    candidates_per_retriever: int = Field(default=20, ge=1)
    # Reranking 20 instead of 10 took three times as long and found no more answers.
    rerank_candidates: int = Field(default=10, ge=1)
    top_k: int = Field(default=4, ge=1)
    # Keeps everything. In the eval, correct and unrelated chunks both score down to
    # about -11, so no cut-off separates them.
    min_rerank_score: float = -12.0

    max_agent_steps: int = Field(default=6, ge=1)
    cache_similarity: float = Field(default=0.95, ge=0.0, le=1.0)
    # Per session. An address may send three times as many.
    chat_limit_per_minute: int = Field(default=20, ge=1)

    langfuse_public_key: str = ""
    langfuse_secret_key: SecretStr = SecretStr("")
    langfuse_host: str = "https://cloud.langfuse.com"

    # Relative to the project root, where the server and the tests are started.
    data_dir: Path = Path("data")

    @property
    def usage_log_path(self) -> Path:
        return self.data_dir / "usage_log.jsonl"

    @property
    def model_cache_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def judge_model_name(self) -> str:
        return self.judge_model or self.llm_model

    @model_validator(mode="after")
    def _check_candidates(self) -> Settings:
        for name in ("candidates_per_retriever", "rerank_candidates"):
            value = getattr(self, name)
            if value < self.top_k:
                raise ValueError(
                    f"{name.upper()} must be at least TOP_K, got {value} < {self.top_k}"
                )
        return self


@cache
def get_settings() -> Settings:
    """Settings, read once per process. Tests call get_settings.cache_clear()."""
    return Settings()
