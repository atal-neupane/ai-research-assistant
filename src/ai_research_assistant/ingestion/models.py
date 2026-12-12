"""Data models used by document ingestion."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Chunk:
    """A retrievable, citation-aware passage from a paper."""

    chunk_id: str
    paper_id: str
    title: str
    text: str
    section: str
    year: int | None = None
    subsection: str | None = None
    source_location: str | None = None
    chunk_type: str = "text"
    table_label: str | None = None


@dataclass(frozen=True, slots=True)
class PaperSection:
    """A normalized section of a parsed paper."""

    title: str
    text: str
    level: int
    source_location: str


@dataclass(frozen=True, slots=True)
class PaperTable:
    """A table or tabular block extracted from a paper."""

    caption: str
    rows: tuple[tuple[str, ...], ...]
    source_location: str
    label: str | None = None


@dataclass(frozen=True, slots=True)
class ParsedPaper:
    """Normalized paper content ready for chunking."""

    paper_id: str
    title: str
    abstract: str
    sections: tuple[PaperSection, ...]
    tables: tuple[PaperTable, ...]
    source_location: str
    authors: tuple[str, ...] = ()
    year: int | None = None
