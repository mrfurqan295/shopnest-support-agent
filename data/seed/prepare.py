"""Fill a new database: tables, fake shop, product catalog and search index.

python -m data.seed.prepare         # the database from .env
python -m data.seed.prepare --ask   # asks for the URL of a hosted one

Leaves existing data alone, so it can run at every start. To start over, run
generate_data, catalog and build_index instead.
"""

from __future__ import annotations

import logging
import os
import re
import sys
from datetime import date
from getpass import getpass

from psycopg.conninfo import conninfo_to_dict

from data.seed.catalog import load_catalog
from data.seed.generate_data import build_dataset, load
from support_agent import db
from support_agent.config import get_settings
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


def find_url(pasted: str) -> str | None:
    match = re.search(r"postgres(?:ql)?://[^\s'\"]+", pasted)
    # Neon shows the address of its connection pooler first. Loading needs a direct connection.
    return match.group().replace("-pooler.", ".") if match else None


def ask_for_url() -> str:
    """Typed into a command, the URL and its password would stay in the shell history."""
    while True:
        if url := find_url(getpass("Paste the database URL (it stays hidden), then Enter: ")):
            return url
        logger.info("That was no postgresql:// URL. Nothing has changed.")


def describe(url: str) -> str:
    target = conninfo_to_dict(url)
    return f"{target.get('dbname')} on {target.get('host')}"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if "--ask" in sys.argv[1:]:
        os.environ["DATABASE_URL"] = ask_for_url()
    logger.info("Database: %s", describe(get_settings().database_url.get_secret_value()))
    prepare()
    db.close_pool()
