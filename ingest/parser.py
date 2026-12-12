"""Parse the LaTeX archives listed in the project manifest."""

import csv
import json
from dataclasses import asdict
from pathlib import Path

from ai_research_assistant.ingestion.chunker import PaperChunker
from ai_research_assistant.ingestion.parser import LatexPaperParser


def main() -> None:
    project_dir = Path(__file__).resolve().parent.parent
    manifest_path = project_dir / "manifest.csv"
    archive_dir = project_dir / "data" / "latex"
    output_dir = project_dir / "data" / "parsed"

    title_fallbacks: dict[str, str] = {}
    year_fallbacks: dict[str, int] = {}
    with manifest_path.open(newline="", encoding="utf-8") as manifest:
        for row in csv.DictReader(manifest):
            paper_id = row["arxiv_id"].strip()
            if paper_id:
                title_fallbacks[paper_id] = row["title"].strip()
                year_fallbacks[paper_id] = int(row["date"])

    archives = sorted(archive_dir.glob("*.tar.gz"))
    papers = LatexPaperParser().parse_archives(
        archives,
        output_dir,
        title_fallbacks,
        year_fallbacks,
    )

    chunks = PaperChunker().chunk_papers(papers)
    chunks_path = project_dir / "data" / "chunks.jsonl"
    with chunks_path.open("w", encoding="utf-8") as output:
        for chunk in chunks:
            output.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")

    for paper in papers:
        print(
            f"{paper.paper_id}: {paper.title} "
            f"({len(paper.sections)} sections, {len(paper.tables)} tables)"
        )
    print(f"Wrote {len(chunks)} chunks to {chunks_path}")


if __name__ == "__main__":
    main()
