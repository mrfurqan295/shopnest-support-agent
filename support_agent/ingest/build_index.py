"""Build the search index: parse, chunk, embed and store the help pages.

Run:  python -m support_agent.ingest.build_index
"""

from __future__ import annotations

import logging
from pathlib import Path

from support_agent import db
from support_agent.config import get_settings
from support_agent.embeddings import count_tokens, embed_passages
from support_agent.ingest.chunking import chunk_sections
from support_agent.ingest.parse import parse_folder

logger = logging.getLogger(__name__)

HELP_DIR = Path(__file__).parents[2] / "data" / "help_center"

_INSERT = """
INSERT INTO help_chunks (doc, section_title, category, url, position, text, embedding)
VALUES (%(doc)s, %(section_title)s, %(category)s, %(url)s, %(position)s, %(text)s, %(embedding)s)
"""


def build_index(folder: Path = HELP_DIR) -> int:
    """Replace the whole index and return the number of chunks."""
    settings = get_settings()
    chunks = chunk_sections(
        parse_folder(folder),
        count_tokens=count_tokens,
        max_tokens=settings.chunk_size_tokens,
        overlap_tokens=settings.chunk_overlap_tokens,
    )
    vectors = embed_passages([chunk.text for chunk in chunks])
    rows = [
        {**chunk.model_dump(), "embedding": vector}
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]
    # One transaction: searches see the old index until the new one is complete.
    with db.transaction() as conn:
        conn.execute("DELETE FROM help_chunks")
        conn.execute("DELETE FROM answer_cache")
        conn.cursor().executemany(_INSERT, rows)
    return len(chunks)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    db.apply_schema()
    logger.info("Indexed %d chunks", build_index())
    db.close_pool()


if __name__ == "__main__":
    main()
