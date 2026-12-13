"""Search the product catalog.

Meaning finds the right kind of product, and SQL applies the price limits, so a wish such
as "under $500" holds for every result. The model never compares prices itself.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from decimal import Decimal
from typing import Any, Literal

from support_agent import db
from support_agent.config import get_settings
from support_agent.embeddings import embed_query
from support_agent.observability import span
from support_agent.retrieval.hybrid import fuse
from support_agent.retrieval.rerank import rerank
from support_agent.schemas import CatalogItem

Sort = Literal["best_match", "price_low", "price_high"]

_FIELDS = "id, name, brand, department, category, price, description, final_sale"
_IN_RANGE = """
    (%(min_price)s::numeric IS NULL OR price >= %(min_price)s)
    AND (%(max_price)s::numeric IS NULL OR price <= %(max_price)s)
"""

_BY_MEANING = f"""
SELECT {_FIELDS}, 1 - (embedding <=> %(embedding)s) AS score
FROM catalog
WHERE {_IN_RANGE}
ORDER BY embedding <=> %(embedding)s, id
LIMIT %(limit)s
"""

# Words are joined with OR, for the same reason as in keyword.py.
_BY_WORDS = f"""
WITH q AS (
    SELECT replace(plainto_tsquery('english', %(query)s)::text, '&', '|')::tsquery AS query
)
SELECT {_FIELDS}, ts_rank_cd(search_text, q.query) AS score
FROM catalog, q
WHERE search_text @@ q.query AND {_IN_RANGE}
ORDER BY score DESC, id
LIMIT %(limit)s
"""

# "Sony headphones, cheapest first": the products of the department that contain the most
# words of the query. Words that no product contains, such as "cheapest", change nothing.
_BY_PRICE = f"""
WITH matches AS (
    SELECT *, cardinality(ARRAY(
        SELECT unnest(tsvector_to_array(to_tsvector('english', %(query)s)))
        INTERSECT SELECT unnest(tsvector_to_array(search_text))
    )) AS score
    FROM catalog
    WHERE department = %(department)s AND {_IN_RANGE}
)
SELECT {_FIELDS}, score
FROM matches
WHERE score = (SELECT max(score) FROM matches)
ORDER BY price {{direction}}, id
LIMIT %(limit)s
"""

_HOW_MANY = f"""
SELECT count(*) AS products, min(price) AS lowest, max(price) AS highest
FROM catalog
WHERE department = %(department)s AND {_IN_RANGE}
  AND search_text @@ plainto_tsquery('english', %(query)s)
"""

_DEPARTMENTS = f"""
SELECT department, count(*) AS products, min(price) AS lowest, max(price) AS highest
FROM catalog
WHERE (%(department)s::text IS NULL OR department = %(department)s) AND {_IN_RANGE}
GROUP BY department
ORDER BY department
"""


def search(
    query: str,
    *,
    min_price: Decimal | None = None,
    max_price: Decimal | None = None,
    sort: Sort = "best_match",
    limit: int = 5,
) -> list[CatalogItem]:
    """Products that fit `query`, all inside the price limits."""
    prices = {"min_price": min_price, "max_price": max_price}
    with span("find_products", kind="retriever", input=query, metadata={"sort": sort}) as step:
        found = _best_matches(query, prices)
        if found and sort != "best_match":
            direction = "ASC" if sort == "price_low" else "DESC"
            params = prices | {"query": query, "department": main_department(found), "limit": limit}
            found = _fetch(_BY_PRICE.format(direction=direction), params)
        found = found[:limit]
        step.update(output=[f"{item.name} (${item.price})" for item in found])
    return found


def main_department(items: Sequence[CatalogItem]) -> str:
    """The department that the best results come from. First place counts most."""
    weights: Counter[str] = Counter()
    for rank, item in enumerate(items, start=1):
        weights[item.department] += 1 / rank
    return weights.most_common(1)[0][0]


def departments(
    department: str | None = None,
    *,
    min_price: Decimal | None = None,
    max_price: Decimal | None = None,
) -> list[dict[str, Any]]:
    """How many products there are and what they cost, per department."""
    return db.fetch_all(
        _DEPARTMENTS,
        {"department": department, "min_price": min_price, "max_price": max_price},
    )


def how_many(
    query: str,
    department: str,
    *,
    min_price: Decimal | None = None,
    max_price: Decimal | None = None,
) -> dict[str, Any]:
    """How many products of the department contain every word of the query, and their prices."""
    params = {"query": query, "department": department}
    [row] = db.fetch_all(_HOW_MANY, params | {"min_price": min_price, "max_price": max_price})
    return row


def by_meaning(query: str, prices: dict[str, Any], limit: int) -> list[CatalogItem]:
    return _fetch(_BY_MEANING, prices | {"embedding": embed_query(query), "limit": limit})


def by_words(query: str, prices: dict[str, Any], limit: int) -> list[CatalogItem]:
    return _fetch(_BY_WORDS, prices | {"query": query, "limit": limit})


def _best_matches(query: str, prices: dict[str, Any]) -> list[CatalogItem]:
    """The products the reranker is sure about, or else those of one department.

    Without this step "gaming laptop" starts with a streaming box for games. On 62
    questions it raised the share of right results from 77% to 94%.
    """
    settings = get_settings()
    each = settings.candidates_per_retriever
    meaning = by_meaning(query, prices, each)
    found = fuse([meaning, by_words(query, prices, each)])
    ranked = rerank(query, found[: settings.rerank_candidates], top_k=settings.rerank_candidates)
    # The score is a logit, so above 0 means "more likely a match than not".
    sure = [item for item in ranked if item.score > 0]
    if sure or not ranked:
        return sure
    # Only the meaning decides here. "For 8 year old" also matches the words of an 8-piece
    # cookware set, and a birthday present became a frying pan.
    department = main_department(meaning)
    in_department = [item for item in ranked if item.department == department]
    return in_department or [item for item in meaning if item.department == department]


def _fetch(sql: str, params: dict[str, Any]) -> list[CatalogItem]:
    return [CatalogItem(**row) for row in db.fetch_all(sql, params)]
