"""Turn help pages (Markdown, HTML, PDF) into titled sections of plain text.

Table rows become "Column: value; Column: value", because a bare "$12.99" in a
search result says nothing about which column it came from.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Literal, NamedTuple

import pdfplumber
from bs4 import BeautifulSoup, Tag

from support_agent.schemas import Section

HEADING_FONT_SIZE = 12
TITLE_FONT_SIZE = 16


class _Block(NamedTuple):
    kind: Literal["title", "heading", "text"]
    text: str


class _PageInfo(NamedTuple):
    category: str
    url: str


def parse_folder(folder: Path) -> list[Section]:
    """Every section of every help page, in file-name order."""
    paths = sorted(p for p in folder.iterdir() if p.suffix in _PARSERS)
    return [section for path in paths for section in parse_file(path)]


def parse_file(path: Path) -> list[Section]:
    parser = _PARSERS.get(path.suffix)
    if parser is None:
        raise ValueError(f"Can't parse {path.name}: expected one of {sorted(_PARSERS)}")
    info, blocks = parser(path)
    return _to_sections(path.stem, info, blocks)


def _to_sections(doc: str, info: _PageInfo, blocks: Iterable[_Block]) -> list[Section]:
    """Group text blocks under the heading above them. Empty sections are dropped."""
    doc_title = title = doc
    grouped: list[tuple[str, list[str]]] = []
    for block in blocks:
        if block.kind == "title":
            doc_title = title = block.text
            grouped.append((title, []))
        elif block.kind == "heading":
            title = block.text
            grouped.append((title, []))
        else:
            if not grouped:
                grouped.append((title, []))
            grouped[-1][1].append(block.text)
    return [
        Section(
            doc=doc,
            doc_title=doc_title,
            title=title,
            category=info.category,
            url=info.url,
            text="\n".join(texts),
        )
        for title, texts in grouped
        if texts
    ]


def _table_rows(rows: Sequence[Sequence[str | None]]) -> list[_Block]:
    cells = [[" ".join((cell or "").split()) for cell in row] for row in rows]
    header, *body = cells
    return [
        _Block(
            "text",
            "- " + "; ".join(f"{name}: {value}" for name, value in zip(header, row, strict=True)),
        )
        for row in body
    ]


# --- Markdown ---


def _clean_markdown(text: str) -> str:
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    return text.replace("**", "").replace("`", "")


def _parse_markdown(path: Path) -> tuple[_PageInfo, list[_Block]]:
    _, front_matter, body = path.read_text(encoding="utf-8").split("---\n", 2)
    meta = dict(line.split(": ", 1) for line in front_matter.strip().splitlines())

    blocks: list[_Block] = []
    # Blank lines separate paragraphs, lists and tables.
    for part in re.split(r"\n\s*\n", body.strip()):
        lines = [_clean_markdown(line.strip()) for line in part.splitlines()]
        if lines[0].startswith("# "):
            blocks.append(_Block("title", lines[0][2:]))
        elif lines[0].startswith("## "):
            blocks.append(_Block("heading", lines[0][3:]))
        elif lines[0].startswith("|"):
            rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines]
            blocks += _table_rows([rows[0], *rows[2:]])  # rows[1] is the |---| line
        else:
            blocks += [_Block("text", line) for line in lines]
    return _PageInfo(meta["category"], meta["url"]), blocks


# --- HTML ---


def _html_text(element: Tag) -> str:
    return " ".join(element.get_text().split())


def _html_meta(soup: BeautifulSoup, name: str) -> str:
    tag = soup.find("meta", attrs={"name": name})
    if not isinstance(tag, Tag):
        raise ValueError(f"Missing <meta name={name!r}>")
    return str(tag["content"])


def _parse_html(path: Path) -> tuple[_PageInfo, list[_Block]]:
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
    info = _PageInfo(_html_meta(soup, "category"), _html_meta(soup, "url"))

    blocks: list[_Block] = []
    # Only <main> holds content; the menu and footer repeat on every page.
    for element in soup.select("main > *"):
        if element.name == "h1":
            blocks.append(_Block("title", _html_text(element)))
        elif element.name == "h2":
            blocks.append(_Block("heading", _html_text(element)))
        elif element.name in ("ul", "ol"):
            for number, item in enumerate(element.find_all("li"), start=1):
                marker = "-" if element.name == "ul" else f"{number}."
                blocks.append(_Block("text", f"{marker} {_html_text(item)}"))
        elif element.name == "table":
            rows = [
                [_html_text(cell) for cell in row.find_all(["th", "td"])]
                for row in element.find_all("tr")
            ]
            blocks += _table_rows(rows)
        else:
            blocks.append(_Block("text", _html_text(element)))
    return info, blocks


# --- PDF ---


def _parse_pdf(path: Path) -> tuple[_PageInfo, list[_Block]]:
    blocks: list[_Block] = []
    with pdfplumber.open(path) as pdf:
        info = _PageInfo(pdf.metadata["Subject"], f"/help/{path.stem}")
        for page in pdf.pages:
            blocks += _pdf_page_blocks(page)
    return info, blocks


def _pdf_page_blocks(page: pdfplumber.page.Page) -> list[_Block]:
    tables = page.find_tables()

    def outside_tables(obj: dict) -> bool:
        middle = (obj["top"] + obj["bottom"]) / 2
        return not any(table.bbox[1] <= middle <= table.bbox[3] for table in tables)

    # Table words are also part of the page text, so read them only as tables.
    placed: list[tuple[float, list[_Block]]] = [
        (table.bbox[1], _table_rows(table.extract())) for table in tables
    ]
    for line in page.filter(outside_tables).extract_text_lines():
        size = line["chars"][0]["size"]
        if size >= TITLE_FONT_SIZE:
            kind = "title"
        elif size > HEADING_FONT_SIZE:
            kind = "heading"
        else:
            kind = "text"
        placed.append((line["top"], [_Block(kind, line["text"])]))
    placed.sort(key=lambda item: item[0])
    return [block for _, blocks in placed for block in blocks]


_PARSERS = {".md": _parse_markdown, ".html": _parse_html, ".pdf": _parse_pdf}
