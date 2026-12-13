"""An LLM that grades answers: my own correctness check and two DeepEval metrics.

All calls go through llm.py like every other call, so they count against the budget.
"""

from __future__ import annotations

import os
from typing import Any

# Both must be set before the import: DeepEval loads .env into the environment and
# sends usage statistics unless told not to.
os.environ["DEEPEVAL_DISABLE_DOTENV"] = "1"
os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "1"

from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric  # noqa: E402
from deepeval.models import DeepEvalBaseLLM  # noqa: E402
from deepeval.test_case import LLMTestCase  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from support_agent import llm  # noqa: E402
from support_agent.config import get_settings  # noqa: E402
from support_agent.prompts import load_prompt  # noqa: E402

MAX_JUDGE_TOKENS = 1500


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


class Verdict(BaseModel):
    """Two yes/no questions instead of a score from 0 to 10.

    As a score (DeepEval's GEval) the small judge model failed 3 of 8 right answers.
    """

    understood: str
    conflict: bool
    missing: bool


class Grades(BaseModel):
    correct: bool
    # Why the judge said so, for checking the judge itself.
    reason: str
    # From 0 to 1. None when the agent used no source, so there is nothing to compare with.
    faithfulness: float | None = None
    relevancy: float | None = None


def grade(question: str, answer: str, *, expected: str, sources: list[str]) -> Grades:
    """Grade one answer. About 6 LLM calls, or 1 without sources."""
    verdict = llm.generate_structured(
        Verdict,
        feature="judge",
        system=load_prompt("judge"),
        user=f"Question: {question}\n\nReference: {expected}\n\nAnswer: {answer}",
        model=get_settings().judge_model_name,
        temperature=0,
        max_tokens=300,
    )[0]
    problems = [name for name in ("conflict", "missing") if getattr(verdict, name)]
    grades = Grades(
        correct=not problems, reason=": ".join([*problems, f"understood as {verdict.understood}"])
    )
    if sources:
        judge = JudgeModel()
        case = LLMTestCase(input=question, actual_output=answer, retrieval_context=sources)
        # The written reasons would cost two more calls and change no score.
        options = {"model": judge, "async_mode": False, "include_reason": False}
        grades.faithfulness = _measure(FaithfulnessMetric(**options), case)
        grades.relevancy = _measure(AnswerRelevancyMetric(**options), case)
    return grades


def _measure(metric: Any, case: LLMTestCase) -> float:
    return float(metric.measure(case, _show_indicator=False))
