"""Split normalized papers into deterministic, citation-aware chunks."""

import re
from collections.abc import Iterable

from ai_research_assistant.ingestion.models import Chunk, ParsedPaper

_WORD_RE = re.compile(r"\S+")
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+")


class PaperChunker:
    """Create reproducible text and table chunks from parsed papers."""

    def __init__(self, max_words: int = 500, overlap_words: int = 50) -> None:
        if max_words < 1:
            raise ValueError("max_words must be greater than zero")
        if overlap_words < 0 or overlap_words >= max_words:
            raise ValueError("overlap_words must be between zero and max_words")
        self.max_words = max_words
        self.overlap_words = overlap_words

    def chunk_paper(self, paper: ParsedPaper) -> list[Chunk]:
        """Chunk one parsed paper, preserving section context and whole tables."""
        chunks: list[Chunk] = []

        if paper.abstract.strip():
            chunks.extend(
                self._make_text_chunks(
                    paper,
                    paper.abstract,
                    section="Abstract",
                    subsection=None,
                    source_location=paper.source_location,
                    section_id="abstract",
                )
            )

        heading_stack: list[tuple[int, str]] = []
        for section_index, paper_section in enumerate(paper.sections, start=1):
            while heading_stack and heading_stack[-1][0] >= paper_section.level:
                heading_stack.pop()
            heading_stack.append((paper_section.level, paper_section.title))

            path = [title for _, title in heading_stack]
            section_title = path[0]
            subsection = " > ".join(path[1:]) or None
            chunks.extend(
                self._make_text_chunks(
                    paper,
                    paper_section.text,
                    section=section_title,
                    subsection=subsection,
                    source_location=paper_section.source_location,
                    section_id=f"s{section_index:04d}",
                )
            )

        for table_index, table in enumerate(paper.tables, start=1):
            chunks.append(
                Chunk(
                    chunk_id=f"{paper.paper_id}:table:{table_index:04d}",
                    paper_id=paper.paper_id,
                    title=paper.title,
                    text=self._format_table(table.caption, table.rows),
                    section="Tables",
                    year=paper.year,
                    subsection=table.caption or table.label,
                    source_location=table.source_location,
                    chunk_type="table",
                    table_label=table.label,
                )
            )

        return chunks

    def chunk_papers(self, papers: Iterable[ParsedPaper]) -> list[Chunk]:
        """Chunk papers in input order."""
        return [chunk for paper in papers for chunk in self.chunk_paper(paper)]

    def _make_text_chunks(
        self,
        paper: ParsedPaper,
        text: str,
        section: str,
        subsection: str | None,
        source_location: str,
        section_id: str,
    ) -> list[Chunk]:
        pieces = self._split_into_pieces(text)
        if not pieces:
            return []

        output: list[Chunk] = []
        current: list[str] = []
        current_words = 0
        chunk_index = 0

        for piece in pieces:
            piece_words = self._word_count(piece)
            if current and current_words + piece_words > self.max_words:
                chunk_index += 1
                output.append(
                    self._build_chunk(
                        paper,
                        current,
                        section,
                        subsection,
                        source_location,
                        section_id,
                        chunk_index,
                    )
                )
                current, current_words = self._overlap_suffix(
                    current,
                    min(self.overlap_words, self.max_words - piece_words),
                )

            current.append(piece)
            current_words += piece_words

        if current:
            chunk_index += 1
            output.append(
                self._build_chunk(
                    paper,
                    current,
                    section,
                    subsection,
                    source_location,
                    section_id,
                    chunk_index,
                )
            )
        return output

    def _split_into_pieces(self, text: str) -> list[str]:
        pieces: list[str] = []
        paragraphs = re.split(r"\n\s*\n", text.strip())
        for paragraph in paragraphs:
            paragraph = re.sub(r"\s+", " ", paragraph).strip()
            if not paragraph:
                continue
            sentences = _SENTENCE_BOUNDARY_RE.split(paragraph)
            for sentence in sentences:
                sentence = sentence.strip()
                if not sentence:
                    continue
                if self._word_count(sentence) <= self.max_words:
                    pieces.append(sentence)
                else:
                    pieces.extend(self._split_oversized_sentence(sentence))
        return pieces

    def _split_oversized_sentence(self, sentence: str) -> list[str]:
        words = _WORD_RE.findall(sentence)
        step = self.max_words - self.overlap_words
        pieces: list[str] = []
        start = 0
        while start < len(words):
            pieces.append(" ".join(words[start : start + self.max_words]))
            if start + self.max_words >= len(words):
                break
            start += step
        return pieces

    def _overlap_suffix(
        self,
        pieces: list[str],
        max_suffix_words: int,
    ) -> tuple[list[str], int]:
        suffix: list[str] = []
        word_count = 0
        for piece in reversed(pieces):
            piece_words = self._word_count(piece)
            if word_count + piece_words > max_suffix_words:
                break
            suffix.insert(0, piece)
            word_count += piece_words
        return suffix, word_count

    def _build_chunk(
        self,
        paper: ParsedPaper,
        pieces: list[str],
        section: str,
        subsection: str | None,
        source_location: str,
        section_id: str,
        chunk_index: int,
    ) -> Chunk:
        return Chunk(
            chunk_id=f"{paper.paper_id}:{section_id}:c{chunk_index:04d}",
            paper_id=paper.paper_id,
            title=paper.title,
            text=" ".join(pieces),
            section=section,
            year=paper.year,
            subsection=subsection,
            source_location=source_location,
        )

    @staticmethod
    def _word_count(text: str) -> int:
        return len(_WORD_RE.findall(text))

    @staticmethod
    def _format_table(
        caption: str,
        rows: tuple[tuple[str, ...], ...],
    ) -> str:
        lines: list[str] = []
        if caption:
            lines.append(f"Table: {caption}")
        lines.extend(" | ".join(cell for cell in row) for row in rows)
        return "\n".join(lines)
