"""The product catalog the agent can search: 32 products of our own, which the orders
use, and about 10,000 real ones (data/catalog/README.md).

Load it into the database:                  python -m data.seed.catalog
After a change to the products, run first:  python -m data.seed.catalog --embed
"""

from __future__ import annotations

import hashlib
import json
import logging
import sys
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path

import numpy as np

from data.seed.generate_data import CATALOG
from support_agent import db
from support_agent.config import get_settings
from support_agent.embeddings import embed_passages
from support_agent.schemas import CatalogItem

logger = logging.getLogger(__name__)

FOLDER = Path(__file__).parents[1] / "catalog"
PRODUCTS = FOLDER / "products.jsonl"
# Embedding everything takes about five minutes on a laptop, so the result is kept.
EMBEDDINGS = FOLDER / "embeddings.npz"

_OWN_DEPARTMENTS = {
    "Wireless headphones": "Headphones",
    "Bluetooth speaker": "Portable speakers",
    "Smartwatch": "Smartwatches and fitness trackers",
    "10-inch tablet": "Tablets",
    "Mechanical keyboard": "Keyboards and mice",
    "USB-C fast charger": "Phone chargers",
    "Refurbished e-reader": "E-readers",
    "Last-season earbuds": "Headphones",
    "Espresso machine": "Coffee and espresso",
    "Stand mixer": "Kitchen appliances",
    "Cast iron pan": "Cookware",
    "Hair dryer": "Hair care",
    "clothing": "Clothing",
    "shoes": "Shoes",
    "home": "Home and living",
    "beauty": "Skin care",
    "toys": "Toys and learning",
    "books": "Books",
}

_COLUMNS = ("id", "name", "brand", "department", "category", "price", "description", "final_sale")


def read_items() -> list[CatalogItem]:
    own = [
        CatalogItem(
            id=number,
            name=name,
            brand=None,
            department=_OWN_DEPARTMENTS.get(name) or _OWN_DEPARTMENTS[category],
            category=category,
            price=Decimal(price),
            description="",
            final_sale=final_sale,
        )
        for number, (name, category, price, final_sale) in enumerate(CATALOG, start=1)
    ]
    with PRODUCTS.open(encoding="utf-8") as file:
        return own + [CatalogItem(**json.loads(line)) for line in file]


def embed(items: Sequence[CatalogItem]) -> np.ndarray:
    return np.stack(embed_passages([item.text for item in items]))


def read_embeddings(items: Sequence[CatalogItem]) -> np.ndarray | None:
    """The saved vectors, or None if they were made from other products or another model."""
    if not EMBEDDINGS.exists():
        return None
    with np.load(EMBEDDINGS) as saved:
        if str(saved["key"]) != _key(items):
            return None
        return saved["vectors"].astype(np.float32)


def store(items: Sequence[CatalogItem], vectors: np.ndarray) -> None:
    """Replace the whole catalog."""
    with db.transaction() as conn:
        conn.execute("DELETE FROM catalog")
        copy = f"COPY catalog ({', '.join(_COLUMNS)}, embedding) FROM STDIN WITH (FORMAT BINARY)"
        with conn.cursor().copy(copy) as writer:
            writer.set_types(
                ["int4", "text", "text", "text", "text", "numeric", "text", "bool", "vector"]
            )
            for item, vector in zip(items, vectors, strict=True):
                writer.write_row([*(getattr(item, name) for name in _COLUMNS), vector])


def load_catalog() -> int:
    """Fill the catalog table and return the number of products."""
    items = read_items()
    vectors = read_embeddings(items)
    if vectors is None:
        logger.info("The saved embeddings don't fit. Making new ones takes a few minutes.")
        vectors = embed(items)
    store(items, vectors)
    return len(items)


def _key(items: Sequence[CatalogItem]) -> str:
    texts = "\n".join(item.text for item in items)
    return hashlib.sha256(f"{get_settings().embedding_model}\n{texts}".encode()).hexdigest()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if "--embed" in sys.argv[1:]:
        items = read_items()
        # Half precision: a quarter of the download, and the ranking stays the same.
        vectors = embed(items).astype(np.float16)
        np.savez_compressed(EMBEDDINGS, key=_key(items), vectors=vectors)
        logger.info("Embedded %d products.", len(items))
        return
    db.apply_schema()
    logger.info("Loaded %d products.", load_catalog())
    db.close_pool()


if __name__ == "__main__":
    main()
