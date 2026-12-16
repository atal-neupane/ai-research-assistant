"""Parse manifest papers and write citation-aware chunks."""

import csv
import json
from dataclasses import asdict
from pathlib import Path

from arxiv_to_prompt import process_latex_source
from latex2json import LatexParser, TokenBuilder

from ai_research_assistant.ingestion.chunker import PaperChunker
from ai_research_assistant.ingestion.json_normalizer import normalize_tokens
from ai_research_assistant.ingestion.models import Chunk


def main() -> None:
    project_dir = Path(__file__).resolve().parent.parent
    manifest_path = project_dir / "manifest.csv"

    papers: list[str] = []

    with manifest_path.open(newline="", encoding="utf-8") as manifest:
        for row in csv.DictReader(manifest):
            paper_id = row["arxiv_id"].strip()
            papers.append(paper_id)

    chunker = PaperChunker()
    chunks: list[Chunk] = []
    for paper in papers:
        flatten_tex = process_latex_source(
            paper,
            keep_comments=False,
            remove_appendix_section=True,
            expand_macros_flag=True,
        )

        parser = LatexParser()
        tokens = parser.parse(flatten_tex)
        builder = TokenBuilder()
        structured_tokens = builder.build(tokens)
        json_data = [
            token.model_dump(mode="json", exclude_none=True)
            for token in structured_tokens
        ]
        normalized_paper = normalize_tokens(
            json_data,
            paper_id=paper,
            source_location=f"https://arxiv.org/abs/{paper}",
        )
        chunks.extend(chunker.chunk_paper(normalized_paper))

    chunks_path = project_dir / "data" / "chunks.jsonl"
    with chunks_path.open("w", encoding="utf-8") as output:
        for chunk in chunks:
            output.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
    print(f"Wrote {len(chunks)} chunks to {chunks_path}")


if __name__ == "__main__":
    main()
