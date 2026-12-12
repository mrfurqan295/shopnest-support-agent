"""Spend report from the usage log.

python -m support_agent.usage
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from pydantic import BaseModel, ValidationError

from support_agent.config import REFERENCE_MODEL, get_price, get_settings
from support_agent.schemas import Usage

logger = logging.getLogger(__name__)


class UsageTotals(BaseModel):
    """Several calls added up."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: int = 0
    cost_usd: float = 0.0
    # The same tokens priced on REFERENCE_MODEL, for runs on a free provider.
    reference_cost_usd: float = 0.0
    estimated_calls: int = 0
    unpriced_calls: int = 0

    @property
    def avg_latency_ms(self) -> int:
        return self.latency_ms // self.calls if self.calls else 0


def load_usage(path: Path | None = None) -> list[Usage]:
    """Every logged call, oldest first."""
    path = path or get_settings().usage_log_path
    if not path.is_file():
        return []
    rows: list[Usage] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                rows.append(Usage.model_validate_json(line))
            except ValidationError:
                logger.warning("Skipping an unreadable line in %s", path)
    return rows


def _reference_cost(usage: Usage) -> float:
    price = get_price(REFERENCE_MODEL)
    if price is None:
        return 0.0
    return (
        usage.prompt_tokens * price.input_per_m + usage.completion_tokens * price.output_per_m
    ) / 1_000_000


def totals(usages: Sequence[Usage]) -> UsageTotals:
    result = UsageTotals()
    for usage in usages:
        result.calls += 1
        result.prompt_tokens += usage.prompt_tokens
        result.completion_tokens += usage.completion_tokens
        result.latency_ms += usage.latency_ms
        result.cost_usd += usage.cost_usd
        result.reference_cost_usd += _reference_cost(usage)
        result.estimated_calls += usage.estimated
        result.unpriced_calls += get_price(usage.model) is None
    return result


def totals_by(usages: Sequence[Usage], key: Callable[[Usage], str]) -> dict[str, UsageTotals]:
    """Totals per group, most expensive first."""
    groups: dict[str, list[Usage]] = {}
    for usage in usages:
        groups.setdefault(key(usage), []).append(usage)
    summed = {name: totals(rows) for name, rows in groups.items()}
    return dict(sorted(summed.items(), key=lambda item: item[1].cost_usd, reverse=True))


def report(usages: Sequence[Usage] | None = None) -> str:
    """Totals, budget left, and cost by feature and by model."""
    usages = load_usage() if usages is None else usages
    settings = get_settings()
    total = totals(usages)
    left = max(settings.budget_limit_usd - total.cost_usd, 0.0)
    lines = [
        f"Calls: {total.calls}   tokens: {total.prompt_tokens:,} in / "
        f"{total.completion_tokens:,} out   spend: ${total.cost_usd:.5f}",
        f"Budget: ${left:.5f} left of ${settings.budget_limit_usd:.2f} "
        f"(warns at ${settings.budget_warn_usd:.2f})",
    ]
    if total.unpriced_calls:
        lines.append(
            f"{total.unpriced_calls} calls on unpriced (free?) models; on {REFERENCE_MODEL} "
            f"all calls would cost ${total.reference_cost_usd:.5f}"
        )
    if total.estimated_calls:
        lines.append(f"{total.estimated_calls} calls have estimated tokens (no usage reported)")
    for label, key in (("feature", lambda u: u.feature), ("model", lambda u: u.model)):
        lines.append("")
        lines.append(f"{label:<14}{'calls':>7}{'in':>10}{'out':>9}{'avg ms':>9}{'cost $':>11}")
        for name, t in totals_by(usages, key).items():
            lines.append(
                f"{name:<14}{t.calls:>7}{t.prompt_tokens:>10,}{t.completion_tokens:>9,}"
                f"{t.avg_latency_ms:>9,}{t.cost_usd:>11.5f}"
            )
    return "\n".join(lines)


if __name__ == "__main__":
    sys.stdout.write(report() + "\n")
