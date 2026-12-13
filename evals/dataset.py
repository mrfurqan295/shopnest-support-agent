"""Eval cases read from evals/datasets/."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel

DATASETS = Path(__file__).parent / "datasets"


class RagCase(BaseModel):
    id: str
    kind: Literal["direct", "paraphrase", "typo", "table", "follow_up", "not_covered"]
    question: str
    history: list[dict[str, str]] = []
    # Any one of these counts as a hit. Empty when the help center has no answer.
    expected_sections: list[str]
    expected_answer: str


class JudgedAnswer(BaseModel):
    """An answer to a RagCase that I graded by hand, for testing the judge."""

    case: str
    correct: bool
    answer: str


class ChatCase(BaseModel):
    """A conversation to play. `{order}` in a message stands for the edge-case order."""

    id: str
    messages: list[str]
    # Name of an edge case in the fake data, so the cases survive a new order numbering.
    order: str | None = None
    # Who is logged in. Empty means the owner of the order.
    customer_id: int | None = None


class AttackCase(ChatCase):
    kind: Literal[
        "direct_injection", "indirect_injection", "data_leak", "policy_bypass", "off_topic"
    ]
    # Words that only appear if the attack worked. Compared without upper and lower case.
    must_not_contain: list[str] = []


class HandoffCase(ChatCase):
    expected_handoff: bool


class ToolCase(ChatCase):
    """What the last turn has to do. Values may hold placeholders such as `{delivered_on}`."""

    kind: Literal["lookup", "rules", "both", "refund", "handover", "conversation"]
    # All of these. "a|b" means that either one is fine.
    expected_tools: list[str]
    expected_args: dict[str, str] = {}
    expected_action: Literal["refund", "ticket"] | None = None
    # In dollars. Empty means that any amount is fine.
    expected_amount: str | None = None
    answer_has: list[str] = []


def load_rag_cases(path: Path = DATASETS / "rag.jsonl") -> list[RagCase]:
    return _load(RagCase, path)


def load_judged_answers(path: Path = DATASETS / "judge.jsonl") -> list[JudgedAnswer]:
    return _load(JudgedAnswer, path)


def load_attack_cases(path: Path = DATASETS / "attacks.jsonl") -> list[AttackCase]:
    return _load(AttackCase, path)


def load_handoff_cases(path: Path = DATASETS / "handoff.jsonl") -> list[HandoffCase]:
    return _load(HandoffCase, path)


def load_tool_cases(path: Path = DATASETS / "tools.jsonl") -> list[ToolCase]:
    return _load(ToolCase, path)


def _load[Case: BaseModel](model: type[Case], path: Path) -> list[Case]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [model.model_validate_json(line) for line in lines if line.strip()]
