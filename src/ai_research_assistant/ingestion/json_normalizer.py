"""Normalize parsed LaTeX token JSON into papers ready for chunking."""

import argparse
import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ai_research_assistant.ingestion.models import (
    PaperSection,
    PaperTable,
    ParsedPaper,
)

_WHITESPACE_RE = re.compile(r"\s+")
_SKIP_TYPES = {"abstract", "bibliography", "section", "table"}


def _walk(value: Any):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _walk(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk(child)


def _text(value: Any, skip_types: set[str] | None = None) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(_text(item, skip_types) for item in value)
    if isinstance(value, dict):
        if value.get("type") in (skip_types or set()):
            return ""
        return _text(value.get("content", ""), skip_types)
    return ""


def _clean_text(value: Any, skip_types: set[str] | None = None) -> str:
    return _WHITESPACE_RE.sub(" ", _text(value, skip_types)).strip()


def _paper_year(paper_id: str) -> int | None:
    match = re.match(r"^(\d{2})\d{2}\.", paper_id)
    return 2000 + int(match.group(1)) if match else None


def _table_rows(table: dict[str, Any]) -> tuple[tuple[str, ...], ...]:
    rows: list[tuple[str, ...]] = []
    for tabular in _walk(table.get("content", [])):
        if tabular.get("type") != "tabular":
            continue
        content = tabular.get("content")
        if not isinstance(content, list):
            continue
        for raw_row in content:
            cells = raw_row if isinstance(raw_row, list) else [raw_row]
            row = tuple(_clean_text(cell) for cell in cells)
            if any(row):
                rows.append(row)
    return tuple(rows)


def _normalize_table(table: dict[str, Any], source_location: str) -> PaperTable:
    caption = ""
    for node in _walk(table.get("content", [])):
        if node.get("type") == "caption":
            caption = _clean_text(node.get("content", ""))
            break
    labels = table.get("labels", [])
    label = labels[0] if isinstance(labels, list) and labels else None
    if isinstance(labels, str):
        label = labels
    return PaperTable(
        caption=caption,
        rows=_table_rows(table),
        source_location=source_location,
        label=label,
    )


def normalize_tokens(
    tokens: list[dict[str, Any]],
    paper_id: str,
    source_location: str,
) -> ParsedPaper:
    """Convert a latex2json token list into the ingestion model."""
    if not isinstance(tokens, list):
        raise TypeError("Parsed JSON must contain a list of tokens")

    nodes = list(_walk(tokens))
    title = next(
        (
            _clean_text(node.get("content", ""))
            for node in nodes
            if node.get("type") == "title" and _clean_text(node.get("content", ""))
        ),
        "",
    )
    if not title:
        title = next(
            (
                _clean_text(node.get("content", ""))
                for node in nodes
                if node.get("command") == r"\title"
                and _clean_text(node.get("content", ""))
            ),
            paper_id,
        )

    abstract = next(
        (
            _clean_text(node.get("content", ""))
            for node in nodes
            if node.get("type") == "abstract" and _clean_text(node.get("content", ""))
        ),
        "",
    )

    sections = tuple(
        PaperSection(
            title=_clean_text(node.get("title", "")) or "Untitled",
            text=_clean_text(node.get("content", ""), _SKIP_TYPES),
            level=int(node.get("level", 1)),
            source_location=source_location,
        )
        for node in nodes
        if node.get("type") == "section"
        and _clean_text(node.get("content", ""), _SKIP_TYPES)
    )

    if not sections:
        document = next(
            (node for node in nodes if node.get("type") == "document"), None
        )
        document_text = (
            _clean_text(document.get("content", ""), _SKIP_TYPES | {"author", "title"})
            if document
            else ""
        )
        if document_text:
            sections = (
                PaperSection(
                    title="Document",
                    text=document_text,
                    level=1,
                    source_location=source_location,
                ),
            )

    tables = tuple(
        paper_table
        for node in nodes
        if node.get("type") == "table"
        for paper_table in [_normalize_table(node, source_location)]
        if paper_table.caption or paper_table.rows
    )
    authors = tuple(
        dict.fromkeys(
            author
            for node in nodes
            if node.get("type") == "author"
            if (author := _clean_text(node.get("content", "")))
        )
    )

    return ParsedPaper(
        paper_id=paper_id,
        title=title,
        abstract=abstract,
        sections=sections,
        tables=tables,
        source_location=source_location,
        authors=authors,
        year=_paper_year(paper_id),
    )


def normalize_json(
    tokens: list[dict[str, Any]],
    paper_id: str,
    source_location: str,
) -> dict[str, Any]:
    """Normalize one token list into JSON-serializable paper data."""
    return asdict(normalize_tokens(tokens, paper_id, source_location))


def normalize_json_files(
    input_dir: Path,
    output_dir: Path,
) -> list[ParsedPaper]:
    """Normalize supported JSON token files under a directory."""
    input_dir = input_dir.resolve()
    papers: list[ParsedPaper] = []
    for source in sorted(input_dir.rglob("*.json")):
        data = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(data, list) or not any(
            isinstance(item, dict) and "type" in item for item in data
        ):
            print(f"Skipping unsupported JSON: {source.relative_to(input_dir)}")
            continue

        relative_source = source.relative_to(input_dir).as_posix()
        paper = normalize_tokens(data, source.stem, relative_source)
        destination = output_dir / relative_source
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(asdict(paper), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        papers.append(paper)
        print(
            f"Normalized {paper.paper_id}: {len(paper.sections)} sections, "
            f"{len(paper.tables)} tables -> {destination}"
        )

    if not papers:
        raise ValueError(f"No supported token JSON files found in {input_dir}")
    return papers


def main() -> None:
    project_dir = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=project_dir / "data" / "parsed",
        help="Directory containing parsed token JSON (default: data/parsed)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_dir / "data" / "normalized",
        help="Directory for chunker-ready paper JSON (default: data/normalized)",
    )
    args = parser.parse_args()
    normalize_json_files(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
