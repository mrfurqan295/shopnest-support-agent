"""Tests for reading the usage log back into totals and reports."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from support_agent import llm, usage
from support_agent.config import get_settings
from support_agent.schemas import Usage

START = datetime(2026, 12, 9, 10, 0, tzinfo=UTC)


def _log(
    feature: str,
    *,
    model: str = "gpt-4o-mini",
    tokens_in: int = 1000,
    tokens_out: int = 100,
    minutes: int = 0,
    estimated: bool = False,
) -> Usage:
    row = Usage(
        timestamp=START + timedelta(minutes=minutes),
        feature=feature,
        model=model,
        prompt_tokens=tokens_in,
        completion_tokens=tokens_out,
        latency_ms=1000,
        cost_usd=llm.cost_usd(model, tokens_in, tokens_out),
        estimated=estimated,
    )
    llm.log_usage(row)
    return row


def test_an_empty_log_gives_zero_totals() -> None:
    assert usage.load_usage() == []
    assert usage.totals([]).calls == 0
    assert usage.totals([]).avg_latency_ms == 0


def test_totals_add_up_every_call() -> None:
    _log("chat")
    _log("chat", tokens_in=3000, tokens_out=500)
    total = usage.totals(usage.load_usage())

    assert (total.calls, total.prompt_tokens, total.completion_tokens) == (2, 4000, 600)
    # 4000 x $0.15/M + 600 x $0.60/M
    assert total.cost_usd == pytest.approx(0.00096)
    assert total.avg_latency_ms == 1000


def test_a_corrupt_line_is_skipped_not_fatal() -> None:
    _log("chat")
    with get_settings().usage_log_path.open("a", encoding="utf-8") as handle:
        handle.write('{"timestamp": "2026-12-09T10:0\n')
    _log("router")
    assert [u.feature for u in usage.load_usage()] == ["chat", "router"]


def test_groups_are_sorted_by_cost() -> None:
    _log("chat")
    _log("agent", tokens_in=5000, tokens_out=900)
    _log("chat")
    groups = usage.totals_by(usage.load_usage(), key=lambda u: u.feature)

    assert list(groups) == ["agent", "chat"]
    assert groups["chat"].calls == 2


def test_free_models_cost_nothing_but_show_the_paid_price() -> None:
    _log("chat", model="llama-3.1-8b-instant", tokens_in=1000, tokens_out=100)
    total = usage.totals(usage.load_usage())

    assert total.cost_usd == 0.0
    assert total.unpriced_calls == 1
    assert total.reference_cost_usd == pytest.approx((1000 * 0.15 + 100 * 0.60) / 1_000_000)


def test_the_report_shows_totals_groups_budget_and_warnings() -> None:
    _log("chat")
    _log("chat", model="llama-3.1-8b-instant", estimated=True)
    text = usage.report()

    assert "Calls: 2" in text
    assert "left of $2.00" in text
    assert "1 calls on unpriced (free?) models" in text
    assert "1 calls have estimated tokens" in text
    assert "feature" in text and "llama-3.1-8b-instant" in text
