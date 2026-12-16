import json

from ai_research_assistant.ingestion.chunker import PaperChunker
from ai_research_assistant.ingestion.json_normalizer import (
    normalize_json,
    normalize_tokens,
)


def test_normalize_tokens_builds_chunker_ready_paper():
    paper = normalize_tokens(
        [
            {
                "type": "document",
                "content": [
                    {
                        "type": "abstract",
                        "content": [{"type": "text", "content": "An abstract."}],
                    },
                    {
                        "type": "section",
                        "title": [{"type": "text", "content": "Results"}],
                        "level": 1,
                        "content": [
                            {"type": "text", "content": "We report 27.1 dB."},
                            {
                                "type": "table",
                                "labels": ["tab:results"],
                                "content": [
                                    {
                                        "type": "caption",
                                        "content": [
                                            {"type": "text", "content": "Scores"}
                                        ],
                                    },
                                    {
                                        "type": "tabular",
                                        "content": [
                                            [
                                                {"type": "text", "content": "Method"},
                                                "PSNR",
                                            ],
                                            ["Ours", "27.1"],
                                        ],
                                    },
                                ],
                            },
                        ],
                    },
                ],
            },
            {"type": "title", "content": [{"type": "text", "content": "A Paper"}]},
            {
                "type": "author",
                "content": [{"type": "text", "content": "Ada Lovelace"}],
            },
        ],
        "2308.04079",
        "2308.04079.json",
    )

    assert paper.paper_id == "2308.04079"
    assert paper.title == "A Paper"
    assert paper.abstract == "An abstract."
    assert paper.year == 2023
    assert paper.authors == ("Ada Lovelace",)
    assert [
        (section.title, section.text, section.level) for section in paper.sections
    ] == [("Results", "We report 27.1 dB.", 1)]
    assert paper.tables[0].caption == "Scores"
    assert paper.tables[0].rows == (("Method", "PSNR"), ("Ours", "27.1"))
    assert paper.tables[0].label == "tab:results"
    chunks = PaperChunker().chunk_paper(paper)
    assert any(chunk.chunk_type == "table" and "27.1" in chunk.text for chunk in chunks)


def test_normalize_tokens_falls_back_to_document_body_when_sections_are_missing():
    paper = normalize_tokens(
        [{"type": "document", "content": [{"type": "text", "content": "Body text."}]}],
        "paper-id",
        "paper-id.json",
    )

    assert [(section.title, section.text) for section in paper.sections] == [
        ("Document", "Body text.")
    ]
    assert paper.year is None


def test_normalize_json_returns_json_serializable_data_for_parser():
    normalized = normalize_json(
        [{"type": "title", "content": [{"type": "text", "content": "A Paper"}]}],
        paper_id="2308.04079",
        source_location="2308.04079.json",
    )

    encoded = json.dumps(normalized)
    assert json.loads(encoded)["paper_id"] == "2308.04079"
    assert normalized["title"] == "A Paper"
