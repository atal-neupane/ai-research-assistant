"""Tests for indexing a newly added arXiv paper."""

import io
import tarfile

import pytest

from ai_research_assistant.config import Settings
from ai_research_assistant.ingestion import indexing


def _source_archive() -> bytes:
    source = (
        br"\title{A Test Paper}"
        br"\begin{document}"
        br"\begin{abstract}An abstract for the test paper.\end{abstract}"
        br"\section{Introduction}This paper describes a test method."
        br"\end{document}"
    )
    archive_buffer = io.BytesIO()
    with tarfile.open(fileobj=archive_buffer, mode="w:gz") as archive:
        info = tarfile.TarInfo("main.tex")
        info.size = len(source)
        archive.addfile(info, io.BytesIO(source))
    return archive_buffer.getvalue()


def test_index_paper_embeds_and_upserts_chunks(monkeypatch):
    archive_bytes = _source_archive()
    upserted = []

    class FakeResult:
        def source_url(self):
            return "https://arxiv.org/src/2308.04079"

    class FakeClient:
        def results(self, _search):
            return iter([FakeResult()])

    class FakeEmbeddings:
        def __init__(self, **_kwargs):
            pass

        def embed_documents(self, texts):
            assert texts
            return [[0.1, 0.2] for _ in texts]

    class FakeStore:
        def __init__(self, **_kwargs):
            pass

        def initialize(self):
            pass

        def upsert(self, chunks, embeddings):
            upserted.append((chunks, embeddings))

    monkeypatch.setattr(indexing.arxiv, "Client", FakeClient)
    monkeypatch.setattr(
        indexing,
        "urlopen",
        lambda *_args, **_kwargs: io.BytesIO(archive_bytes),
    )
    monkeypatch.setattr(indexing, "CloudflareWorkersAIEmbeddings", FakeEmbeddings)
    monkeypatch.setattr(indexing, "PGVectorStore", FakeStore)
    settings = Settings(
        cloudflare_account_id="account",
        cloudflare_api_token="token",
        database_url="postgresql://unused",
        embedding_dimensions=2,
    )

    chunk_count = indexing.index_paper(
        "2308.04079",
        "Fallback title",
        "2023",
        settings,
    )

    assert chunk_count == 2
    assert len(upserted) == 1
    chunks, embeddings = upserted[0]
    assert [chunk.paper_id for chunk in chunks] == ["2308.04079"] * 2
    assert {chunk.title for chunk in chunks} == {"A Test Paper"}
    assert {chunk.year for chunk in chunks} == {2023}
    assert len(embeddings) == len(chunks)


def test_index_paper_rejects_invalid_id_before_network(monkeypatch):
    monkeypatch.setattr(
        indexing.arxiv,
        "Client",
        lambda: (_ for _ in ()).throw(AssertionError("network should not be used")),
    )

    with pytest.raises(indexing.PaperIngestionError, match="valid arXiv ID"):
        indexing.index_paper(
            "../invalid",
            "Invalid paper",
            "2023",
            Settings(),
        )
