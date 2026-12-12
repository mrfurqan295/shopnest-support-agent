"""Compare retrieval modes: hit rate@k and MRR, without an LLM judge.

python -m evals.run_retrieval_eval                      # all modes
python -m evals.run_retrieval_eval --modes vector hybrid

Only the rewrite mode calls the LLM, once per follow-up question.
"""

from __future__ import annotations

import argparse
import logging
import time
from collections import defaultdict
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import get_args

from pydantic import BaseModel

from evals.dataset import RagCase, load_rag_cases
from evals.metrics import hit_rate, mean_reciprocal_rank, reciprocal_rank
from support_agent import db, usage
from support_agent.config import RetrievalMode, get_settings
from support_agent.retrieval.query_rewrite import rewrite
from support_agent.retrieval.search import search

RESULTS = Path(__file__).parent / "results"


class Row(BaseModel):
    id: str
    kind: str
    # What was searched for: the question, or its rewritten form.
    query: str
    expected: list[str]
    found: list[str]
    reciprocal_rank: float
    top_score: float | None
    latency_ms: int


class ModeResult(BaseModel):
    mode: str
    questions: int
    hit_rate: float
    mrr: float
    avg_latency_ms: int
    # Hit rate for each kind of question.
    by_kind: dict[str, float]
    settings: dict[str, str | int | float]
    rows: list[Row]


def run_mode(mode: RetrievalMode, cases: Sequence[RagCase]) -> ModeResult:
    rows = [_run_case(mode, case) for case in cases]
    answerable = [row for row in rows if row.expected]
    by_kind: dict[str, list[float]] = defaultdict(list)
    for row in answerable:
        by_kind[row.kind].append(row.reciprocal_rank)
    ranks = [row.reciprocal_rank for row in answerable]
    settings = get_settings()
    return ModeResult(
        mode=mode,
        questions=len(answerable),
        hit_rate=hit_rate(ranks),
        mrr=mean_reciprocal_rank(ranks),
        avg_latency_ms=sum(row.latency_ms for row in answerable) // len(answerable),
        by_kind={kind: hit_rate(values) for kind, values in by_kind.items()},
        settings=settings.model_dump(
            include={
                "embedding_model",
                "rerank_model",
                "llm_model",
                "chunk_size_tokens",
                "chunk_overlap_tokens",
                "candidates_per_retriever",
                "rerank_candidates",
                "top_k",
                "min_rerank_score",
            }
        ),
        rows=rows,
    )


def _run_case(mode: RetrievalMode, case: RagCase) -> Row:
    started = time.perf_counter()
    query = case.question
    # Rewritten here instead of inside search(), so the query can be saved.
    if mode == "hybrid_rerank_rewrite" and case.history:
        query = rewrite(query, case.history)
    chunks = search(query, mode=mode)
    latency_ms = int((time.perf_counter() - started) * 1000)
    found = [chunk.key for chunk in chunks]
    return Row(
        id=case.id,
        kind=case.kind,
        query=query,
        expected=case.expected_sections,
        found=found,
        reciprocal_rank=reciprocal_rank(found, case.expected_sections),
        top_score=chunks[0].score if chunks else None,
        latency_ms=latency_ms,
    )


def _save(result: ModeResult) -> Path:
    model = get_settings().embedding_model.split("/")[-1]
    path = RESULTS / f"{date.today()}_{result.mode}_{model}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")
    return path


def _rewrite_calls() -> int:
    return sum(row.feature == "rewrite" for row in usage.load_usage())


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    modes = list(get_args(RetrievalMode))
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--modes", nargs="+", choices=modes, default=modes)
    args = parser.parse_args()

    cases = load_rag_cases()
    follow_ups = sum(bool(case.history) for case in cases)
    search("warm up the models", mode="hybrid_rerank")  # keeps load time out of the latency

    results = []
    for mode in args.modes:
        calls_before = _rewrite_calls()
        result = run_mode(mode, cases)
        # A failed rewrite falls back to the question, which would quietly
        # score this mode as if it had no rewriting at all.
        if mode == "hybrid_rerank_rewrite" and _rewrite_calls() - calls_before != follow_ups:
            raise SystemExit("Some rewrite calls failed. Check LLM_API_KEY; nothing was saved.")
        _save(result)
        results.append(result)

    kinds = sorted({kind for result in results for kind in result.by_kind})
    k = get_settings().top_k
    print(f"| Setup | Hit rate@{k} | MRR | Avg ms | " + " | ".join(kinds) + " |")
    print("|---" * (4 + len(kinds)) + "|")
    for r in results:
        by_kind = " | ".join(f"{r.by_kind.get(kind, 0):.0%}" for kind in kinds)
        print(f"| {r.mode} | {r.hit_rate:.1%} | {r.mrr:.3f} | {r.avg_latency_ms} | {by_kind} |")
    db.close_pool()


if __name__ == "__main__":
    main()
