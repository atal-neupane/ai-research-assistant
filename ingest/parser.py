"""Parse the LaTeX archives listed in the project manifest."""

import csv
from pathlib import Path

from ai_research_assistant.ingestion.parser import LatexPaperParser


def main() -> None:
    project_dir = Path(__file__).resolve().parent.parent
    manifest_path = project_dir / "manifest.csv"
    archive_dir = project_dir / "data" / "latex"
    output_dir = project_dir / "data" / "parsed"

    title_fallbacks: dict[str, str] = {}
    with manifest_path.open(newline="", encoding="utf-8") as manifest:
        for row in csv.DictReader(manifest):
            paper_id = row["arxiv_id"].strip()
            if paper_id:
                title_fallbacks[paper_id] = row["title"].strip()

    archives = sorted(archive_dir.glob("*.tar.gz"))
    papers = LatexPaperParser().parse_archives(
        archives,
        output_dir,
        title_fallbacks,
    )

    for paper in papers:
        print(
            f"{paper.paper_id}: {paper.title} "
            f"({len(paper.sections)} sections, {len(paper.tables)} tables)"
        )


if __name__ == "__main__":
    main()
