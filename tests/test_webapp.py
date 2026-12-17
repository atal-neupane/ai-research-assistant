"""Tests for the Django dashboard and manifest editing flow."""

import csv
import os

import django
import pytest
from django.test import Client

os.environ.setdefault(
    "DJANGO_SETTINGS_MODULE",
    "ai_research_assistant.webapp.settings",
)
django.setup()

from ai_research_assistant.generation.answer import Answer, Citation
from ai_research_assistant.ingestion.indexing import PaperIngestionError
from ai_research_assistant.webapp import views
from ai_research_assistant.webapp.manifest import MANIFEST_FIELDS


@pytest.fixture
def manifest(tmp_path, monkeypatch):
    path = tmp_path / "manifest.csv"
    monkeypatch.setenv("MANIFEST_PATH", str(path))
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerow(
            {
                "arxiv_id": "2308.04079",
                "title": "Gaussian Splatting",
                "date": "2023",
                "venue": "ACM",
                "category": "original",
                "code_url": "https://example.com",
                "is_thesis_baseline": "yes",
                "status": "downloaded",
            }
        )
    return path


def test_dashboard_pages_have_separate_purpose(manifest):
    client = Client()
    overview = client.get("/")
    ask = client.get("/ask/")
    papers = client.get("/papers/")

    assert overview.status_code == 200
    assert b"Overview" in overview.content
    assert b"Gaussian Splatting" in overview.content
    assert b"Edit" in overview.content
    assert b"Remove" in overview.content
    assert b"View all" not in overview.content
    assert b"Question" not in overview.content

    assert ask.status_code == 200
    assert b"Question" in ask.content
    assert b"Paper manifest" not in ask.content
    assert b"loading-spinner" in ask.content
    assert b"Searching papers" in ask.content

    assert papers.status_code == 200
    assert b"Paper manifest" in papers.content
    assert b"Gaussian Splatting" in papers.content
    assert b"Add paper" in papers.content


def test_manifest_form_has_save_loading_state(manifest):
    response = Client().get("/manifest/add/")

    assert response.status_code == 200
    assert b"save-paper-button" in response.content
    assert b"loading-spinner" in response.content
    assert b"Saving paper" in response.content
    assert b"data-save-error" in response.content
    assert b"fetch(manifestForm.action" in response.content


def test_manifest_can_be_added_edited_and_removed(manifest, monkeypatch):
    indexed = []
    monkeypatch.setattr(
        views,
        "index_paper",
        lambda paper_id, title, date: indexed.append((paper_id, title, date)) or 3,
    )
    client = Client()
    added = client.post(
        "/manifest/add/",
        {
            "arxiv_id": "2311.17245",
            "title": "LightGaussian",
            "date": "2023",
            "venue": "NeurIPS",
            "category": "compression",
            "code_url": "",
            "is_thesis_baseline": "yes",
            "status": "downloaded",
        },
    )
    assert added.status_code == 302
    assert indexed == [("2311.17245", "LightGaussian", "2023")]

    with manifest.open(newline="", encoding="utf-8") as source:
        papers = list(csv.DictReader(source))
    assert papers[1]["status"] == "indexed"

    edited = client.post(
        "/manifest/1/edit/",
        {
            "arxiv_id": "2311.17245",
            "title": "LightGaussian Updated",
            "date": "2023",
            "venue": "NeurIPS",
            "category": "compression",
            "code_url": "",
            "is_thesis_baseline": "yes",
            "status": "indexed",
        },
    )
    assert edited.status_code == 302

    with manifest.open(newline="", encoding="utf-8") as source:
        papers = list(csv.DictReader(source))
    assert papers[1]["title"] == "LightGaussian Updated"
    assert papers[1]["status"] == "indexed"

    deleted = client.post("/manifest/1/delete/")
    assert deleted.status_code == 302
    with manifest.open(newline="", encoding="utf-8") as source:
        assert len(list(csv.DictReader(source))) == 1


def test_failed_paper_indexing_is_reported_and_saved_in_manifest(
    manifest,
    monkeypatch,
):
    def fail_indexing(*_args):
        raise PaperIngestionError("Cloudflare is unavailable.")

    monkeypatch.setattr(views, "index_paper", fail_indexing)
    response = Client().post(
        "/manifest/add/",
        {
            "arxiv_id": "2311.17245",
            "title": "LightGaussian",
            "date": "2023",
            "venue": "NeurIPS",
            "category": "compression",
            "code_url": "",
            "is_thesis_baseline": "yes",
            "status": "downloaded",
        },
    )

    assert response.status_code == 502
    assert b"Cloudflare is unavailable." in response.content
    with manifest.open(newline="", encoding="utf-8") as source:
        papers = list(csv.DictReader(source))
    assert papers[1]["status"] == "indexing failed"


def test_manifest_rejects_non_arxiv_ids(manifest):
    response = Client().post(
        "/manifest/add/",
        {
            "arxiv_id": "../papers",
            "title": "Invalid paper",
            "date": "2023",
            "is_thesis_baseline": "no",
        },
    )

    assert response.status_code == 400
    assert b"Enter a valid arXiv ID." in response.content


def test_query_uses_existing_grounded_answer_pipeline(manifest, monkeypatch):
    answer = Answer(
        answer="The paper reports a 15x reduction.",
        citations=[
            Citation(
                paper_id="2311.17245",
                title="LightGaussian",
                section="Results",
                source_id="P1",
                chunk_id="2311.17245:s0001:c0001",
                quote="15x reduction",
            )
        ],
        confidence="high",
        abstained=False,
    )
    calls = []

    def fake_ask_question(question, settings, **kwargs):
        calls.append((question, kwargs))
        return answer

    monkeypatch.setattr(views, "ask_question", fake_ask_question)
    response = Client().post(
        "/query/",
        {
            "question": "What reduction does LightGaussian report?",
            "paper_id": "2311.17245",
            "section": "Results",
            "year": "2023",
            "k": "3",
        },
    )

    assert response.status_code == 200
    assert b"The paper reports a 15x reduction." in response.content
    assert b"15x reduction" in response.content
    assert calls == [
        (
            "What reduction does LightGaussian report?",
            {
                "k": 3,
                "paper_id": "2311.17245",
                "section": "Results",
                "year": 2023,
            },
        )
    ]
