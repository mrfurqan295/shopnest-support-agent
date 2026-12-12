"""Settings loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from support_agent.config import Settings, get_price, get_settings

ENV_EXAMPLE = Path(__file__).parent.parent / ".env.example"


def test_secrets_are_not_exposed_by_repr() -> None:
    settings = Settings(
        database_url="postgresql://shop:db-password@host/db", langfuse_secret_key="lf-secret"
    )
    assert settings.llm_api_key.get_secret_value() == "not-a-real-key"
    for secret in ("not-a-real-key", "db-password", "lf-secret"):
        assert secret not in repr(settings)


def test_usage_log_lives_under_the_data_dir() -> None:
    settings = get_settings()
    assert settings.usage_log_path == settings.data_dir / "usage_log.jsonl"


def test_judge_model_falls_back_to_the_chat_model() -> None:
    assert get_settings().judge_model_name == "gpt-4o-mini"
    assert Settings(judge_model="gpt-5-mini").judge_model_name == "gpt-5-mini"


def test_unknown_retrieval_mode_is_rejected() -> None:
    with pytest.raises(ValidationError, match="retrieval_mode"):
        Settings(retrieval_mode="magic")


@pytest.mark.parametrize("name", ["candidates_per_retriever", "rerank_candidates"])
def test_fewer_candidates_than_results_is_rejected(name: str) -> None:
    with pytest.raises(ValidationError, match=name.upper()):
        Settings(top_k=4, **{name: 3})


def test_env_example_lists_every_setting() -> None:
    lines = ENV_EXAMPLE.read_text(encoding="utf-8").splitlines()
    documented = {line.split("=")[0].lower() for line in lines if "=" in line and line[0] != "#"}
    assert documented == set(Settings.model_fields) - {"data_dir"}


def test_price_lookup() -> None:
    price = get_price("gpt-4o-mini")
    assert price is not None
    assert (price.input_per_m, price.output_per_m) == (0.15, 0.60)
    assert get_price("no-such-model") is None
