import pytest

from ai_research_assistant.ingestion.chunker import PaperChunker
from ai_research_assistant.ingestion.models import (
    PaperSection,
    PaperTable,
    ParsedPaper,
)


def _paper() -> ParsedPaper:
    return ParsedPaper(
        paper_id="1234.5678",
        title="A Test Paper",
        abstract="We study retrieval.",
        sections=(
            PaperSection(
                title="Method",
                text="Pruning removes low-scoring Gaussians. "
                "Quantization reduces storage requirements.",
                level=1,
                source_location="paper/main.tex",
            ),
            PaperSection(
                title="Results",
                text="We report PSNR and FPS.",
                level=1,
                source_location="paper/results.tex",
            ),
            PaperSection(
                title="Compression",
                text="The method uses quantization.",
                level=2,
                source_location="paper/results.tex",
            ),
        ),
        tables=(
            PaperTable(
                caption="Compression results",
                rows=(("Method", "PSNR"), ("Ours", "27.21")),
                source_location="paper/table.tex",
                label="tab:results",
            ),
        ),
        source_location="paper/main.tex",
        authors=("Ada Lovelace",),
        year=2025,
    )


def test_chunker_preserves_paper_section_and_table_metadata():
    chunks = PaperChunker().chunk_paper(_paper())

    abstract = chunks[0]
    method = next(chunk for chunk in chunks if chunk.section == "Method")
    nested = next(chunk for chunk in chunks if chunk.subsection == "Compression")
    table = next(chunk for chunk in chunks if chunk.chunk_type == "table")

    assert abstract.section == "Abstract"
    assert method.paper_id == "1234.5678"
    assert method.title == "A Test Paper"
    assert method.year == 2025
    assert method.source_location == "paper/main.tex"
    assert nested.section == "Results"
    assert nested.subsection == "Compression"
    assert table.text == ("Table: Compression results\nMethod | PSNR\nOurs | 27.21")
    assert table.table_label == "tab:results"
    assert table.source_location == "paper/table.tex"


def test_chunk_ids_and_output_are_deterministic():
    paper = _paper()
    chunker = PaperChunker()

    assert chunker.chunk_paper(paper) == chunker.chunk_paper(paper)


def test_oversized_text_is_split_with_word_overlap():
    words = [f"word{i}" for i in range(25)]
    paper = ParsedPaper(
        paper_id="1234.5678",
        title="Long Paper",
        abstract=" ".join(words),
        sections=(),
        tables=(),
        source_location="paper/main.tex",
    )

    chunks = PaperChunker(max_words=10, overlap_words=2).chunk_paper(paper)

    assert [len(chunk.text.split()) for chunk in chunks] == [10, 10, 9]
    assert chunks[0].text.split()[-2:] == chunks[1].text.split()[:2]
    assert chunks[1].text.split()[-2:] == chunks[2].text.split()[:2]
    assert [chunk.chunk_id for chunk in chunks] == [
        "1234.5678:abstract:c0001",
        "1234.5678:abstract:c0002",
        "1234.5678:abstract:c0003",
    ]


def test_chunk_word_limit_holds_after_overlap_for_large_sentence():
    paper = ParsedPaper(
        paper_id="1234.5678",
        title="Long Paper",
        abstract=("One two. Three four. " + " ".join(f"word{i}" for i in range(12))),
        sections=(),
        tables=(),
        source_location="paper/main.tex",
    )

    chunks = PaperChunker(max_words=10, overlap_words=4).chunk_paper(paper)

    assert all(len(chunk.text.split()) <= 10 for chunk in chunks)


def test_tables_remain_one_chunk_even_when_larger_than_word_limit():
    table = PaperTable(
        caption="Large table",
        rows=(("Method", "Metrics"), ("Ours", " ".join(["value"] * 20))),
        source_location="table.tex",
    )
    paper = ParsedPaper(
        paper_id="1234.5678",
        title="Table Paper",
        abstract="",
        sections=(),
        tables=(table,),
        source_location="main.tex",
    )

    chunks = PaperChunker(max_words=5, overlap_words=1).chunk_paper(paper)

    assert len(chunks) == 1
    assert chunks[0].chunk_type == "table"
    assert "value value value" in chunks[0].text


@pytest.mark.parametrize(
    ("max_words", "overlap_words"),
    [(0, 0), (10, -1), (10, 10)],
)
def test_invalid_chunk_sizes_raise(max_words, overlap_words):
    with pytest.raises(ValueError):
        PaperChunker(max_words=max_words, overlap_words=overlap_words)
