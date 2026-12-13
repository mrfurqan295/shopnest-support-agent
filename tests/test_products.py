"""The product catalog: loading it and searching it."""

from __future__ import annotations

import json
from collections.abc import Sequence
from decimal import Decimal
from typing import Any

import pytest

from data.seed import catalog
from data.seed.generate_data import CATALOG
from support_agent.agent import tools
from support_agent.agent.tools import ToolContext, run_tool
from support_agent.config import get_settings
from support_agent.retrieval import products
from support_agent.schemas import CatalogItem, ToolCall
from tests.conftest import SEED_DATE


def item(number: int, name: str, department: str, price: str, text: str = "") -> CatalogItem:
    return CatalogItem(
        id=number,
        name=name,
        brand=name.split(" - ")[0],
        department=department,
        category="home" if department == "Microwaves" else "electronics",
        price=Decimal(price),
        description=text,
        final_sale="Clearance" in name,
    )


ITEMS = [
    item(1, "Acme - Zen laptop", "Laptops", "900.00", "gaming graphics"),
    item(2, "Acme - Air laptop", "Laptops", "450.00", "light"),
    item(3, "Bolt - Basic laptop", "Laptops", "199.00", "light"),
    item(4, "Bolt - Game laptop", "Laptops", "650.00", "gaming graphics"),
    item(5, "Sony - Studio headphones", "Headphones", "80.00", "over the ear"),
    item(6, "Sony - Earbud headphones", "Headphones", "20.00", "in the ear"),
    item(7, "Dyna - Earbud headphones", "Headphones", "3.00", "in the ear"),
    item(8, "Koss - Clearance headphones", "Headphones", "9.00", "over the ear"),
    item(9, "Curtis - Compact microwave", "Microwaves", "64.99", "700 watts"),
]


@pytest.fixture
def small_catalog(database: None, fake_embeddings: None, monkeypatch: pytest.MonkeyPatch) -> None:
    catalog.store(ITEMS, catalog.embed(ITEMS))

    def count_words(query: str, found: Sequence[CatalogItem], *, top_k: int) -> list[CatalogItem]:
        """Above 0 only for a product that contains every word of the query."""
        words = query.lower().split()
        scored = [
            product.model_copy(
                update={"score": 0.5 - sum(word not in product.text.lower() for word in words)}
            )
            for product in found
        ]
        return sorted(scored, key=lambda product: -product.score)[:top_k]

    monkeypatch.setattr(products, "rerank", count_words)


def names(found: Sequence[CatalogItem]) -> list[str]:
    return [product.name for product in found]


def call(**arguments: Any) -> Any:
    context = ToolContext(customer_id=1, today=SEED_DATE)
    tool_call = ToolCall(id="1", name="search_products", arguments=json.dumps(arguments))
    result = json.loads(run_tool(tool_call, context).content)
    assert not context.used_customer_data
    return result


def test_the_price_limits_are_never_broken(small_catalog: None) -> None:
    found = products.search("laptop", min_price=Decimal(200), max_price=Decimal(650))
    laptops = [product for product in found if product.department == "Laptops"]
    assert {product.name for product in laptops} == {"Acme - Air laptop", "Bolt - Game laptop"}
    assert all(200 <= product.price <= 650 for product in found)


def test_the_cheapest_comes_from_the_department_the_customer_means(small_catalog: None) -> None:
    found = products.search("laptop", sort="price_low")
    assert names(found) == [
        "Bolt - Basic laptop",
        "Acme - Air laptop",
        "Bolt - Game laptop",
        "Acme - Zen laptop",
    ]


def test_a_brand_or_feature_still_counts_when_sorting_by_price(small_catalog: None) -> None:
    assert names(products.search("sony headphones", sort="price_low")) == [
        "Sony - Earbud headphones",
        "Sony - Studio headphones",
    ]
    assert names(products.search("cheapest gaming laptop", sort="price_high")) == [
        "Acme - Zen laptop",
        "Bolt - Game laptop",
    ]


def test_sure_matches_leave_out_the_rest(small_catalog: None) -> None:
    assert names(products.search("compact microwave")) == ["Curtis - Compact microwave"]
    assert set(names(products.search("light laptop"))) == {
        "Acme - Air laptop",
        "Bolt - Basic laptop",
    }


def test_without_a_sure_match_the_results_stay_in_one_department(small_catalog: None) -> None:
    """ "Gaming laptop" also found a streaming box for games."""
    found = products.search("laptop for my daughter")
    assert {product.department for product in found} == {"Laptops"}


def test_the_meaning_decides_on_the_department_not_the_words(
    small_catalog: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A present "for 8 year old" matched an 8-piece cookware set by its number."""
    headphones, microwave = ITEMS[4:7], ITEMS[8]
    monkeypatch.setattr(products, "by_meaning", lambda *_: headphones)
    monkeypatch.setattr(products, "by_words", lambda *_: [microwave])
    monkeypatch.setattr(
        products,
        "rerank",
        lambda query, found, *, top_k: [
            product.model_copy(update={"score": -1.0})
            for product in sorted(found, key=lambda product: product.department != "Microwaves")
        ],
    )
    # The microwave comes first and would win with 1 against 1/2 + 1/3.
    monkeypatch.setattr(products, "fuse", lambda lists: [microwave, *headphones[:2]])
    found = products.search("present for 700 year old")
    assert {product.department for product in found} == {"Headphones"}


def test_first_place_counts_most_for_the_department() -> None:
    """Counting alone would favour the departments with the most products."""
    microwave, laptops = ITEMS[8], ITEMS[:3]
    assert products.main_department([microwave, *laptops[:2]]) == "Microwaves"
    assert products.main_department([microwave, *laptops]) == "Laptops"


def test_the_overview_lists_every_department(small_catalog: None) -> None:
    assert call()["departments"] == [
        "Headphones: 4 products, $3.00 to $80.00",
        "Laptops: 4 products, $199.00 to $900.00",
        "Microwaves: 1 products, $64.99 to $64.99",
    ]


def test_a_price_without_a_product_asks_for_a_second_search(small_catalog: None) -> None:
    # "A gift for my 8 year old, around 40 dollars" was searched with the price only.
    assert "query" in call(max_price="40")["next_step"]
    assert "query" not in call()["next_step"]


def test_the_model_gets_prices_and_return_rules_from_the_shop(small_catalog: None) -> None:
    found = {product["name"]: product for product in call(query="headphones")["products"]}
    assert found["Sony - Studio headphones"]["price"] == "$80.00"
    assert found["Sony - Studio headphones"]["returns"] == "within 15 days of delivery"
    assert "can't be returned" in found["Koss - Clearance headphones"]["returns"]
    assert call(query="microwave")["products"][0]["returns"] == "within 30 days of delivery"


def test_the_model_learns_how_many_there_are(small_catalog: None) -> None:
    result = call(query="laptop", max_price=700, sort="price_low")
    assert result["all_in_this_price_range"] == "Laptops: 3 products, $199.00 to $650.00"


def test_shown_and_existing_products_are_not_mixed_up(
    small_catalog: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Asked "how many Sony headphones?", the model counted the five it had been shown."""
    assert "found" not in call(query="sony headphones")
    monkeypatch.setattr(tools, "PRODUCTS_SHOWN", 1)
    result = call(query="sony headphones")
    assert len(result["products"]) == 1
    assert result["found"].startswith("We sell 2 of these, from $20.00 to $80.00.")


@pytest.mark.parametrize(
    ("sort", "words"),
    [("best_match", "price_low"), ("price_low", "Cheapest"), ("price_high", "Most expensive")],
)
def test_the_model_learns_how_the_list_is_sorted(
    small_catalog: None, sort: str, words: str
) -> None:
    """It called the first of five best matches, a $3399.99 TV, our cheapest one."""
    assert words in call(query="laptop", sort=sort)["order"]


def test_one_tv_and_many_tvs_are_the_same_word(database: None, fake_embeddings: None) -> None:
    items = [item(1, "Sony - 24 inch - HDTV", "TVs", "99.00"), item(2, "Sony - TV", "TVs", "88.00")]
    catalog.store(items, catalog.embed(items))
    assert products.how_many("sony tv", "TVs")["products"] == 2
    assert products.how_many("sony tvs", "TVs")["products"] == 2


def test_nothing_in_the_price_range_is_said_plainly(small_catalog: None) -> None:
    result = call(query="laptop", max_price=1)
    assert "products" not in result
    assert "nothing" in result["message"].lower()


def test_an_impossible_price_range_is_an_error(small_catalog: None) -> None:
    assert "min_price" in call(query="laptop", min_price=500, max_price=100)["error"]


# The real files


def test_the_catalog_holds_our_own_products_too() -> None:
    items = catalog.read_items()
    own = {product.name: product for product in items if product.id <= len(CATALOG)}
    assert {name for name, *_ in CATALOG} == set(own)
    for name, category, price, final_sale in CATALOG:
        assert (own[name].category, own[name].price) == (category, Decimal(price))
        assert own[name].final_sale == final_sale
    assert len(items) > 10_000
    assert len({product.id for product in items}) == len(items)


def test_the_saved_embeddings_belong_to_the_products() -> None:
    """After a change to the products: python -m data.seed.catalog --embed"""
    items = catalog.read_items()
    vectors = catalog.read_embeddings(items)
    assert vectors is not None
    assert vectors.shape == (len(items), 384)


def test_old_embeddings_are_not_used(monkeypatch: pytest.MonkeyPatch) -> None:
    items = catalog.read_items()
    assert catalog.read_embeddings(items[1:]) is None
    monkeypatch.setenv("EMBEDDING_MODEL", "another/model")
    get_settings.cache_clear()
    assert catalog.read_embeddings(items) is None
