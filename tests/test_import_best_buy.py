"""The importer that turns the open Best Buy file into our catalog."""

from __future__ import annotations

from typing import Any

from data.catalog.import_best_buy import convert


def raw(name: str, path: str, **changes: Any) -> dict[str, Any]:
    return {
        "sku": 5001,
        "name": name,
        "price": 499.99,
        "manufacturer": "Acme",
        "description": "A 15-inch screen",
        "category": [{"id": "x", "name": part} for part in path.split(" > ")],
        **changes,
    }


LAPTOPS = "Computers & Tablets > Laptops > All Laptops"


def test_a_product_gets_a_clean_name_and_our_department() -> None:
    [item] = convert([raw("Acme - Zen® Book™ (Latest Model) - 8GB &amp; SSD", LAPTOPS)])
    assert item == {
        "id": 5001,
        "name": "Acme - Zen Book - 8GB & SSD",
        "brand": "Acme",
        "department": "Laptops",
        "category": "electronics",
        "price": "499.99",
        "description": "A 15-inch screen",
    }


def test_colours_of_one_product_become_one_entry() -> None:
    found = convert(
        [
            raw("Acme - Phone 64GB - Space Gray", "Cell Phones > Unlocked Cell Phones", sku=1),
            raw("Acme - Phone 64GB - Gold", "Cell Phones > Unlocked Cell Phones", sku=2),
            raw("Acme - Phone 128GB - Gold", "Cell Phones > Unlocked Cell Phones", sku=3),
        ]
    )
    assert [item["name"] for item in found] == ["Acme - Phone 64GB", "Acme - Phone 128GB"]
    assert found[0]["description"] == "A 15-inch screen. Colors: Gold, Space Gray"


def test_the_platform_of_a_game_is_not_a_colour() -> None:
    path = "Video Games > PlayStation 4 > PS4 Games"
    [item] = convert([raw("Red Racer - PlayStation 4", path, manufacturer=None)])
    assert item["name"] == "Red Racer - PlayStation 4"
    assert item["brand"] is None


def test_what_does_not_belong_in_our_shop_is_left_out() -> None:
    unwanted = [
        raw("Acme - Laptop sleeve", "Computers & Tablets > Laptop Accessories"),
        raw("Geek Squad Certified Refurbished Laptop", LAPTOPS),
        raw("Acme - Laptop", LAPTOPS, description="Only at Best Buy"),
        raw("Acme - Outdoor TV Cover - Black", "TV & Home Theater > TVs"),
        raw("Acme - Free laptop", LAPTOPS, price=0),
        raw("", LAPTOPS),
        raw("Acme - Camera strap", "Cameras & Camcorders > Digital Cameras"),
        raw("Acme - Decorations", "Cameras & Camcorders > Digital Cameras", price=7.99),
    ]
    assert convert(unwanted) == []
