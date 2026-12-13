"""Fill a new database: tables, fake shop, product catalog and search index.

python -m data.seed.prepare

Leaves existing data alone, so it can run at every start. To start over, run
generate_data, catalog and build_index instead.
"""

from __future__ import annotations

import logging
from datetime import date

from data.seed.catalog import load_catalog
from data.seed.generate_data import build_dataset, load
from support_agent import db
from support_agent.ingest.build_index import build_index

logger = logging.getLogger(__name__)


def prepare() -> None:
    db.apply_schema()
    if db.fetch_one("SELECT 1 FROM orders LIMIT 1"):
        logger.info("The shop data is already there.")
    else:
        load(build_dataset(date.today()))
        logger.info("Created the shop data.")
    if db.fetch_one("SELECT 1 FROM catalog LIMIT 1"):
        logger.info("The product catalog is already there.")
    else:
        logger.info("Loaded %d products.", load_catalog())
    if db.fetch_one("SELECT 1 FROM help_chunks LIMIT 1"):
        logger.info("The search index is already there.")
    else:
        logger.info("Indexed %d chunks of the help center.", build_index())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    prepare()
    db.close_pool()
