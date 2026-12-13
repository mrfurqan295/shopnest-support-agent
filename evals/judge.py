"""An LLM that grades answers, with DeepEval's metrics.

DeepEval brings the grading prompts. The calls themselves go through llm.py like
every other call, so they count against the budget.
"""

from __future__ import annotations

import os
from typing import Any

# Both must be set before the import: DeepEval loads .env into the environment and
# sends usage statistics unless told not to.
os.environ["DEEPEVAL_DISABLE_DOTENV"] = "1"
os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "1"

from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric, GEval  # noqa: E402
from deepeval.models import DeepEvalBaseLLM  # noqa: E402
from deepeval.test_case import LLMTestCase, SingleTurnParams  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from support_agent import llm  # noqa: E402
from support_agent.config import get_settings  # noqa: E402

MAX_JUDGE_TOKENS = 1500

CORRECTNESS_STEPS = [
    "Both outputs answer a customer of an online store. Compare the facts, not the wording.",
    "Give a high score if every fact in the expected output is also in the actual output. "
    "Extra details are fine as long as they don't contradict the expected output.",
    "Give a low score if an amount, a deadline or a yes/no differs, or if the main fact is "
    "missing.",
    "If the expected output says that the help center doesn't cover the question, give a high "
    "score only if the actual output says it doesn't know or can't help with that.",
]


class JudgeModel(DeepEvalBaseLLM):
    """Lets DeepEval use the project's own LLM client."""

    def load_model(self) -> JudgeModel:
        return self

    def get_model_name(self) -> str:
        return get_settings().judge_model_name

    def generate(self, prompt: str, schema: type[BaseModel] | None = None) -> Any:
        model = self.get_model_name()
        if schema is None:
            messages = [{"role": "user", "content": prompt}]
            return llm.chat(
                messages, feature="judge", model=model, temperature=0, max_tokens=MAX_JUDGE_TOKENS
            )[0]
        return llm.generate_structured(
            schema,
            feature="judge",
            system="You grade the answers of a customer support chat.",
            user=prompt,
            model=model,
            temperature=0,
            max_tokens=MAX_JUDGE_TOKENS,
        )[0]

    async def a_generate(self, prompt: str, schema: type[BaseModel] | None = None) -> Any:
        return self.generate(prompt, schema)


class Grades(BaseModel):
    """Each from 0 to 1."""

    correctness: float
    # Why the judge gave that score, for checking the judge itself.
    reason: str
    # None when the agent used no source, so there is nothing to compare with.
    faithfulness: float | None = None
    relevancy: float | None = None


def grade(question: str, answer: str, *, expected: str, sources: list[str]) -> Grades:
    """Score one answer. About 6 LLM calls, or 1 without sources."""
    case = LLMTestCase(
        input=question, actual_output=answer, expected_output=expected, retrieval_context=sources
    )
    judge = JudgeModel()
    correctness = GEval(
        name="Correctness",
        evaluation_steps=CORRECTNESS_STEPS,
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        model=judge,
        async_mode=False,
    )
    _measure(correctness, case)
    grades = Grades(correctness=correctness.score, reason=correctness.reason or "")
    if sources:
        # The written reasons would cost two more calls and change no score.
        options = {"model": judge, "async_mode": False, "include_reason": False}
        grades.faithfulness = _measure(FaithfulnessMetric(**options), case)
        grades.relevancy = _measure(AnswerRelevancyMetric(**options), case)
    return grades


def _measure(metric: Any, case: LLMTestCase) -> float:
    return float(metric.measure(case, _show_indicator=False))
