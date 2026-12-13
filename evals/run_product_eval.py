"""Compare ways to search the product catalog. No LLM call, so it costs nothing.

python -m evals.run_product_eval

"Right results" is the share of the results shown that fit the question, "first right" the
share of questions where the first one does.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from evals.dataset import ProductCase, load_product_cases
from support_agent import db
from support_agent.config import get_settings
from support_agent.retrieval import products
from support_agent.retrieval.hybrid import fuse
from support_agent.retrieval.rerank import rerank
from support_agent.schemas import CatalogItem

RESULTS = Path(__file__).parent / "results"
SHOWN = 5


class SetupResult(BaseModel):
    setup: str
    questions: int
    right_results: float
    first_right: float
    # Case id -> product names, the wrong ones marked with "x".
    found: dict[str, list[str]]


def _vector(query: str, prices: dict[str, Any]) -> list[CatalogItem]:
    return products.by_meaning(query, prices, SHOWN)


def _keyword(query: str, prices: dict[str, Any]) -> list[CatalogItem]:
    return products.by_words(query, prices, SHOWN)


def _hybrid(query: str, prices: dict[str, Any], limit: int = SHOWN) -> list[CatalogItem]:
    each = get_settings().candidates_per_retriever
    found = [products.by_meaning(query, prices, each), products.by_words(query, prices, each)]
    return fuse(found)[:limit]


def _hybrid_rerank(query: str, prices: dict[str, Any]) -> list[CatalogItem]:
    return rerank(query, _hybrid(query, prices, get_settings().rerank_candidates), top_k=SHOWN)


def _final(query: str, prices: dict[str, Any]) -> list[CatalogItem]:
    return products.search(query, **prices, limit=SHOWN)


SETUPS: dict[str, Callable[[str, dict[str, Any]], list[CatalogItem]]] = {
    "vector": _vector,
    "keyword": _keyword,
    "hybrid": _hybrid,
    "hybrid_rerank": _hybrid_rerank,
    "hybrid_rerank_sure": _final,
}


def run_setup(name: str, cases: list[ProductCase]) -> SetupResult:
    shares, firsts, names = [], [], {}
    for case in cases:
        found = SETUPS[name](case.query, {"min_price": None, "max_price": case.max_price})
        fits = [case.fits(item) for item in found]
        shares.append(sum(fits) / len(fits) if fits else 0.0)
        firsts.append(bool(fits) and fits[0])
        names[case.id] = [
            item.name if fit else f"x {item.name}" for item, fit in zip(found, fits, strict=True)
        ]
    return SetupResult(
        setup=name,
        questions=len(cases),
        right_results=sum(shares) / len(cases),
        first_right=sum(firsts) / len(cases),
        found=names,
    )


def main() -> None:
    cases = load_product_cases()
    results = [run_setup(name, cases) for name in SETUPS]
    print(f"| Setup | Right results | First right | ({len(cases)} questions)\n|---|---|---|")
    for result in results:
        print(f"| {result.setup} | {result.right_results:.1%} | {result.first_right:.1%} |")
    path = RESULTS / f"{date.today()}_products.json"
    lines = ",\n".join(result.model_dump_json(indent=2) for result in results)
    path.write_text(f"[\n{lines}\n]\n", encoding="utf-8", newline="\n")
    db.close_pool()


if __name__ == "__main__":
    main()
