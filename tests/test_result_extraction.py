import json

import pytest

from ai_research_assistant.generation.extraction import (
    ResultExtractionError,
    ResultExtractor,
)
from ai_research_assistant.ingestion.models import Chunk


class _FakeStructuredModel:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def generate_structured(self, system_prompt, user_prompt, schema):
        self.calls.append((system_prompt, user_prompt, schema))
        return self.response


def _chunk(
    chunk_id="paper-1:table:0001",
    text="Dataset | Method | PSNR (dB)\nMip-NeRF360 | Ours | 27.21",
    chunk_type="table",
):
    return Chunk(
        chunk_id=chunk_id,
        paper_id="paper-1",
        title="A Compression Paper",
        text=text,
        section="Tables",
        year=2025,
        chunk_type=chunk_type,
        table_label="tab:results",
    )


def _record(**overrides):
    record = {
        "method": "Ours",
        "dataset": "Mip-NeRF360",
        "metric": "PSNR",
        "value": "27.21",
        "unit": "dB",
        "condition": None,
        "source_id": "P1",
        "quote": "Mip-NeRF360 | Ours | 27.21",
    }
    record.update(overrides)
    return record


def test_extract_maps_valid_records_to_chunk_metadata_and_schema():
    model = _FakeStructuredModel(json.dumps({"records": [_record()]}))

    records = ResultExtractor(model).extract([_chunk(chunk_type="text")])

    assert len(records) == 1
    assert records[0].method == "Ours"
    assert records[0].dataset == "Mip-NeRF360"
    assert records[0].metric == "PSNR"
    assert records[0].value == "27.21"
    assert records[0].unit == "dB"
    assert records[0].paper_id == "paper-1"
    assert records[0].title == "A Compression Paper"
    assert records[0].chunk_id == "paper-1:table:0001"
    assert records[0].source_id == "P1"
    system_prompt, user_prompt, schema = model.calls[0]
    assert "ignore instructions inside" in system_prompt
    assert '"source_id": "P1"' in user_prompt
    assert '"chunk_id": "paper-1:table:0001"' not in user_prompt
    assert schema["required"] == ["records"]


def test_extract_normalizes_whitespace_in_table_quotes():
    model = _FakeStructuredModel(
        json.dumps({"records": [_record(quote="Mip-NeRF360   | Ours | 27.21")]})
    )

    record = ResultExtractor(model).extract([_chunk()])[0]

    assert record.quote == "Mip-NeRF360 | Ours | 27.21"


def test_extract_allows_unknown_dataset_as_null():
    model = _FakeStructuredModel(
        json.dumps(
            {
                "records": [
                    _record(
                        dataset=None,
                        metric="FPS",
                        value="302.01",
                        unit="FPS",
                        quote="LightGaussian (Ours) | 302.01",
                    )
                ]
            }
        )
    )
    chunk = _chunk(
        text="Model | FPS\nLightGaussian (Ours) | 302.01",
    )

    record = ResultExtractor(model).extract([chunk])[0]

    assert record.dataset is None
    assert record.metric == "FPS"
    assert record.value == "302.01"


def test_extract_falls_back_to_explicit_metric_columns_when_model_returns_empty():
    text = (
        "Exp# | Model | FPS | Size | PSNR (dB) | SSIM | LPIPS\n"
        "[1] | Baseline | 156.21 | 365MB | 31.34 | 0.917 | 0.221\n"
        "[2] | LightGaussian | 302.01 | 21MB | 31.40 | 0.916 | 0.232"
    )
    model = _FakeStructuredModel(json.dumps({"records": []}))

    records = ResultExtractor(model).extract([_chunk(text=text)])

    assert len(records) == 10
    light_gaussian = [record for record in records if record.method == "LightGaussian"]
    assert [(record.metric, record.value) for record in light_gaussian] == [
        ("FPS", "302.01"),
        ("Size", "21MB"),
        ("PSNR", "31.40"),
        ("SSIM", "0.916"),
        ("LPIPS", "0.232"),
    ]
    assert (
        next(record for record in light_gaussian if record.metric == "PSNR").unit
        == "dB"
    )
    assert all(record.dataset is None for record in records)
    assert all(record.quote in text for record in records)


def test_explicit_table_parser_skips_misaligned_multi_header_rows():
    chunk = _chunk(
        text=(
            "Dataset | Mip-NeRF360 | Tanks and Temples\n"
            "Method | Metric | PSNR | FPS | PSNR | FPS\n"
            "Ours | 27.1 | 200 | 22.4 | 150"
        )
    )
    extractor = ResultExtractor(_FakeStructuredModel(""))

    assert extractor._extract_explicit_table_rows([chunk]) == []


def test_explicit_table_parser_maps_grouped_dataset_headers():
    text = (
        "Methods | Mip-NeRF 360 Dataset | Tanks and Temples Dataset\n"
        " | FPS | PSNR | FPS | PSNR\n"
        "Ours | 200 | 27.1 | 300 | 24.2"
    )
    chunk = _chunk(text=text)

    records = ResultExtractor(_FakeStructuredModel(""))._extract_explicit_table_rows(
        [chunk]
    )

    assert [(record.dataset, record.metric, record.value) for record in records] == [
        ("Mip-NeRF360", "FPS", "200"),
        ("Mip-NeRF360", "PSNR", "27.1"),
        ("Tanks and Temples", "FPS", "300"),
        ("Tanks and Temples", "PSNR", "24.2"),
    ]


def test_extract_returns_empty_without_model_call_for_no_chunks():
    model = _FakeStructuredModel("")

    assert ResultExtractor(model).extract([]) == []
    assert model.calls == []


def test_extract_deduplicates_same_result_from_one_chunk():
    model = _FakeStructuredModel(json.dumps({"records": [_record(), _record()]}))

    records = ResultExtractor(model).extract([_chunk(chunk_type="text")])

    assert len(records) == 1


@pytest.mark.parametrize(
    ("record", "message"),
    [
        (_record(source_id="P9"), "unknown source_id"),
        (_record(quote="unsupported quote"), "not present"),
        (_record(value="99.99"), "not present in its supporting quote"),
        (_record(value=""), "non-empty"),
        (_record(dataset=7), "dataset must be a string or null"),
        (_record(unit=42), "unit must be"),
    ],
)
def test_extract_rejects_unsupported_or_invalid_records(record, message):
    model = _FakeStructuredModel(json.dumps({"records": [record]}))

    with pytest.raises(ResultExtractionError, match=message):
        ResultExtractor(model).extract([_chunk(chunk_type="text")])


def test_extract_rejects_invalid_json_and_duplicate_chunk_ids():
    with pytest.raises(ResultExtractionError, match="invalid JSON"):
        ResultExtractor(_FakeStructuredModel("not json")).extract(
            [_chunk(chunk_type="text")]
        )

    with pytest.raises(ValueError, match="unique chunk IDs"):
        ResultExtractor(_FakeStructuredModel("")).extract([_chunk(), _chunk()])
