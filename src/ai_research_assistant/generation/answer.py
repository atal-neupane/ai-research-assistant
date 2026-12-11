"""Answer and citation response models."""

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class Citation:
    """A passage cited by a generated answer."""

    paper_id: str
    title: str
    section: str
    chunk_id: str
    quote: str


@dataclass(frozen=True, slots=True)
class Answer:
    """A grounded answer returned by the assistant."""

    answer: str
    citations: list[Citation] = field(default_factory=list)
    confidence: str = "low"
    abstained: bool = True
