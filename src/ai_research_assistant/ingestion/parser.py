"""Parse LaTeX paper sources into normalized document sections."""

import re
import tarfile
from collections.abc import Iterable
from pathlib import Path

from ai_research_assistant.ingestion.models import (
    PaperSection,
    PaperTable,
    ParsedPaper,
)

_SECTION_RE = re.compile(r"\\(section|subsection|subsubsection)\*?\s*\{([^{}]+)\}")
_TITLE_RE = re.compile(r"\\title\s*\{([^{}]+)\}")
_AUTHOR_RE = re.compile(r"\\author\s*(?:\[[^\]]*\])?\s*\{([^{}]+)\}")
_ABSTRACT_RE = re.compile(
    r"\\begin\{abstract\}(.*?)\\end\{abstract\}",
    re.DOTALL | re.IGNORECASE,
)
_INPUT_RE = re.compile(
    r"\\(?:input|include)\s*\{([^{}]+)\}",
)
_TABLE_RE = re.compile(
    r"\\begin\{(?:table|table\*)\}(.*?)\\end\{(?:table|table\*)\}",
    re.DOTALL | re.IGNORECASE,
)
_TABULAR_RE = re.compile(
    r"\\begin\{(?:tabular|tabular\*|longtable)\}(?:\{[^{}]*\})?(.*?)"
    r"\\end\{(?:tabular|tabular\*|longtable)\}",
    re.DOTALL | re.IGNORECASE,
)
_COMMENT_RE = re.compile(r"(?<!\\)%.*?$", re.MULTILINE)


def _normalize_latex(text: str) -> str:
    """Convert the useful plain-text portions of LaTeX into readable text."""
    text = _COMMENT_RE.sub("", text)
    text = re.sub(
        r"\\(?:text(?:bf|it|tt|sc|sf|rm)|emph|strong)"
        r"\s*\{([^{}]*)\}",
        r"\1",
        text,
    )
    text = re.sub(
        r"\\(?:cite|ref|pageref|label)\s*(?:\[[^\]]*\])?\s*\{[^{}]*\}", "", text
    )
    text = re.sub(r"\\(?:cite|ref|pageref)\s*[^ \n]+", "", text)
    text = re.sub(r"\\begin\{(?:itemize|enumerate)\}", "", text)
    text = re.sub(r"\\end\{(?:itemize|enumerate)\}", "", text)
    text = re.sub(r"\\item(?:\[[^\]]*\])?", "\n- ", text)
    text = re.sub(
        r"\\(?:CORRECTION|ADDITION|REMOVAL)\s*\{([^{}]*)\}(?:\s*\{[^{}]*\})?",
        r"\1",
        text,
    )
    text = re.sub(
        r"\\(?:maketitle|tableofcontents|newpage|pagebreak|clearpage)", "", text
    )
    text = re.sub(r"\\[A-Za-z]+\*?(?:\s*(?:\[[^\]]*\])?\s*(?:\{[^{}]*\})?)?", " ", text)
    text = text.replace("\\%", "%").replace("\\&", "&")
    text = text.replace("~", " ")
    text = re.sub(r"\$[^$]*\$", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def _plain_table_text(text: str) -> tuple[tuple[str, ...], ...]:
    text = re.sub(r"\\begin\{[^}]+\}.*?\\end\{[^}]+\}", "", text, flags=re.DOTALL)
    text = re.sub(r"\\multicolumn\s*\{[^}]+\}\s*\{[^}]+\}\s*\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\(toprule|midrule|bottomrule|hline)", "", text)

    rows: list[tuple[str, ...]] = []
    for raw_row in re.split(r"\\\\", text):
        raw_row = raw_row.strip().rstrip("&")
        if not raw_row:
            continue
        cells = tuple(_normalize_latex(cell).strip() for cell in raw_row.split("&"))
        if any(cells):
            rows.append(cells)
    return tuple(rows)


class LatexPaperParser:
    """Parse LaTeX source trees into normalized paper documents."""

    def extract_archive(
        self,
        archive_path: str | Path,
        output_dir: str | Path,
        paper_id: str,
    ) -> Path:
        """Safely extract one arXiv LaTeX archive into a paper directory."""
        archive = Path(archive_path)
        destination = Path(output_dir) / paper_id
        destination.mkdir(parents=True, exist_ok=True)

        with tarfile.open(archive, "r:*") as tar:
            for member in tar.getmembers():
                member_path = (destination / member.name).resolve()
                if destination.resolve() not in member_path.parents:
                    raise ValueError(f"Unsafe archive member: {member.name}")
                if member.issym() or member.islnk():
                    raise ValueError(f"Archive links are not allowed: {member.name}")
            tar.extractall(destination)
        return destination

    def flatten_tex_files(self, source_dir: str | Path) -> str:
        """Flatten a local LaTeX project into one LaTeX string."""

        latex_source = process_latex_source(
            local_folder=str(source_dir),
            keep_comments=False,
        )

        if not latex_source:
            raise ValueError("Could not extract LaTeX source.")

        return latex_source

    def parse_directory(
        self,
        source_dir: str | Path,
        paper_id: str,
        title_fallback: str = "",
        year: int | None = None,
    ) -> ParsedPaper:
        """Parse a directory containing an extracted LaTeX paper."""
        source_dir = Path(source_dir)
        root = self._find_root(source_dir)
        if root is None:
            raise ValueError(f"No LaTeX root document found in {source_dir}")

        root_text = root.read_text(encoding="utf-8", errors="replace")
        expanded = self._expand_includes(root, root_text)
        title = self._extract_title(expanded) or title_fallback or root.stem
        authors = self._extract_authors(expanded)
        abstract = self._extract_abstract(expanded)
        sections = self._extract_sections(expanded, root, source_dir)
        tables = self._extract_tables(expanded, root, source_dir)

        return ParsedPaper(
            paper_id=paper_id,
            title=title,
            abstract=abstract,
            sections=sections,
            tables=tables,
            source_location=str(root.relative_to(source_dir)),
            authors=tuple(authors),
            year=year,
        )

    def parse_archive(
        self,
        archive_path: str | Path,
        paper_id: str,
        output_dir: str | Path,
        title_fallback: str = "",
        year: int | None = None,
    ) -> ParsedPaper:
        """Extract and parse one arXiv LaTeX archive."""
        source_dir = self.extract_archive(archive_path, output_dir, paper_id)
        return self.parse_directory(source_dir, paper_id, title_fallback, year)

    def parse_archives(
        self,
        archive_paths: Iterable[str | Path],
        output_dir: str | Path,
        title_fallbacks: dict[str, str] | None = None,
        year_fallbacks: dict[str, int] | None = None,
    ) -> list[ParsedPaper]:
        """Parse multiple archives, deriving paper IDs from archive names."""
        title_fallbacks = title_fallbacks or {}
        year_fallbacks = year_fallbacks or {}
        papers: list[ParsedPaper] = []
        for archive_path in archive_paths:
            archive_path = Path(archive_path)
            match = re.match(r"^(\d+\.\d+)", archive_path.name)
            if not match:
                continue
            paper_id = match.group(1)
            papers.append(
                self.parse_archive(
                    archive_path,
                    paper_id,
                    output_dir,
                    title_fallbacks.get(paper_id, ""),
                    year_fallbacks.get(paper_id),
                )
            )
        return papers

    def _find_root(self, source_dir: Path) -> Path | None:
        readme = source_dir / "00README.json"
        if readme.exists():
            import json

            data = json.loads(readme.read_text(encoding="utf-8"))
            for source in data.get("sources", []):
                if source.get("usage") == "toplevel":
                    candidate = source_dir / source["filename"]
                    if candidate.exists():
                        return candidate

        candidates = [
            source_dir / "main.tex",
            source_dir / "fast_radiance_fields.tex",
            source_dir / "neurips_2024.tex",
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate

        tex_files = list(source_dir.glob("*.tex"))
        if len(tex_files) == 1:
            return tex_files[0]
        return None

    def _expand_includes(
        self,
        root: Path,
        text: str,
        seen: set[Path] | None = None,
        depth: int = 0,
        base_dir: Path | None = None,
    ) -> str:
        if depth >= 20:
            return text
        seen = set(seen or set())
        base_dir = base_dir or root.parent

        def replace(match: re.Match[str]) -> str:
            reference = match.group(1).strip()
            if not reference.endswith(".tex"):
                reference += ".tex"
            candidate = (root.parent / reference).resolve()
            if not candidate.exists():
                candidate = (base_dir / reference).resolve()
            if candidate in seen or not candidate.exists():
                return ""
            next_seen = set(seen)
            next_seen.add(candidate)
            included = candidate.read_text(encoding="utf-8", errors="replace")
            return self._expand_includes(
                candidate,
                included,
                next_seen,
                depth + 1,
                base_dir,
            )

        return _INPUT_RE.sub(replace, text)

    def _extract_title(self, text: str) -> str:
        match = _TITLE_RE.search(text)
        if not match:
            return ""
        return _normalize_latex(match.group(1)).replace("\n", " ").strip()

    def _extract_authors(self, text: str) -> list[str]:
        authors: list[str] = []
        for match in _AUTHOR_RE.finditer(text):
            author = _normalize_latex(match.group(1))
            author = re.sub(r"\\(?:and|inst|thanks)\b[^,]*", "", author)
            author = re.sub(r"\s+", " ", author).strip(" ,")
            if author:
                authors.append(author)
        return authors

    def _extract_abstract(self, text: str) -> str:
        match = _ABSTRACT_RE.search(text)
        if not match:
            return ""
        return _normalize_latex(match.group(1))

    def _extract_sections(
        self,
        text: str,
        root: Path,
        source_dir: Path,
    ) -> tuple[PaperSection, ...]:
        sections: list[PaperSection] = []
        matches = list(_SECTION_RE.finditer(text))
        levels = {"section": 1, "subsection": 2, "subsubsection": 3}

        for index, match in enumerate(matches):
            section_name = match.group(1)
            title = _normalize_latex(match.group(2)).strip()
            start = match.end()
            end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
            section_text = _normalize_latex(text[start:end])
            if section_text:
                sections.append(
                    PaperSection(
                        title=title,
                        text=section_text,
                        level=levels[section_name],
                        source_location=str(root.relative_to(source_dir)),
                    )
                )
        return tuple(sections)

    def _extract_tables(
        self,
        text: str,
        root: Path,
        source_dir: Path,
    ) -> tuple[PaperTable, ...]:
        tables: list[PaperTable] = []
        for table_match in _TABLE_RE.finditer(text):
            table_text = table_match.group(1)
            caption_match = re.search(
                r"\\caption(?:\[[^\]]*\])?\s*\{([^{}]*)\}",
                table_text,
                re.DOTALL,
            )
            caption = _normalize_latex(caption_match.group(1)) if caption_match else ""
            label_match = re.search(r"\\label\{([^{}]+)\}", table_text)
            label = label_match.group(1) if label_match else None

            rows: list[tuple[tuple[str, ...], ...]] = []
            for tabular_match in _TABULAR_RE.finditer(table_text):
                rows.extend(_plain_table_text(tabular_match.group(1)))

            if rows:
                tables.append(
                    PaperTable(
                        caption=caption,
                        rows=tuple(rows),
                        source_location=str(root.relative_to(source_dir)),
                        label=label,
                    )
                )
        return tuple(tables)
