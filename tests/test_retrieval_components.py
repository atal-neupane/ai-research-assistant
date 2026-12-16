import io
import json
from urllib.error import HTTPError

import pytest
from pgvector import Vector

from ai_research_assistant.ingestion.models import Chunk
from ai_research_assistant.retrieval import embeddings, vector_store
from ai_research_assistant.retrieval.embeddings import (
    CloudflareWorkersAIEmbeddings,
    EmbeddingError,
)
from ai_research_assistant.retrieval.vector_store import PGVectorStore


class _Response:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return None

    def read(self):
        return self.payload


def test_cloudflare_embeddings_batches_and_preserves_input_order(monkeypatch):
    requests = []

    def fake_urlopen(request, timeout):
        requests.append((request, timeout))
        batch = json.loads(request.data)["text"]
        return _Response(
            {
                "success": True,
                "result": {"data": [[float(index)] * 3 for index in range(len(batch))]},
            }
        )

    monkeypatch.setattr(embeddings, "urlopen", fake_urlopen)
    provider = CloudflareWorkersAIEmbeddings(
        "account-id",
        "secret-token",
        batch_size=2,
        expected_dimensions=3,
    )

    vectors = provider.embed_documents(["first", "second", "third"])

    assert len(requests) == 2
    assert vectors == [[0.0] * 3, [1.0] * 3, [0.0] * 3]
    request, timeout = requests[0]
    assert request.full_url.endswith("/ai/run/@cf/baai/bge-m3")
    assert request.get_header("Authorization") == "Bearer secret-token"
    assert timeout == 30


def test_cloudflare_embeddings_splits_batches_that_exceed_context(monkeypatch):
    requests = []
    accepted_requests = []

    def fake_urlopen(request, timeout):
        batch = json.loads(request.data)["text"]
        requests.append(batch)
        if sum(len(text) for text in batch) > 60:
            raise HTTPError(
                "https://example.test",
                400,
                "bad request",
                {},
                io.BytesIO(
                    json.dumps(
                        {
                            "errors": [
                                {"message": "Max context reached; model supports 60"}
                            ]
                        }
                    ).encode()
                ),
            )
        accepted_requests.append(batch)
        return _Response(
            {
                "success": True,
                "result": {
                    "data": [[float(len(text))] * 3 for text in batch],
                },
            }
        )

    monkeypatch.setattr(embeddings, "urlopen", fake_urlopen)
    provider = CloudflareWorkersAIEmbeddings(
        "account-id",
        "secret-token",
        batch_size=4,
        expected_dimensions=3,
    )

    vectors = provider.embed_documents(["x" * 40, "x" * 30, "x" * 20, "x" * 10])

    assert vectors == [
        [40.0] * 3,
        [30.0] * 3,
        [20.0] * 3,
        [10.0] * 3,
    ]
    assert requests[0] == ["x" * 40, "x" * 30, "x" * 20, "x" * 10]
    assert max(sum(len(text) for text in batch) for batch in accepted_requests) <= 60


def test_cloudflare_embedding_validates_response_shape(monkeypatch):
    monkeypatch.setattr(
        embeddings,
        "urlopen",
        lambda *_args, **_kwargs: _Response(
            {"success": True, "result": {"data": [[0.1, 0.2]]}}
        ),
    )
    provider = CloudflareWorkersAIEmbeddings(
        "account-id",
        "secret-token",
        expected_dimensions=3,
    )

    with pytest.raises(EmbeddingError, match="Expected 3-dimensional"):
        provider.embed_query("a question")


def test_cloudflare_embedding_errors_do_not_expose_token(monkeypatch):
    def fail_request(*_args, **_kwargs):
        raise HTTPError(
            "https://example.test",
            401,
            "unauthorized",
            {},
            io.BytesIO(b""),
        )

    monkeypatch.setattr(embeddings, "urlopen", fail_request)
    provider = CloudflareWorkersAIEmbeddings(
        "account-id",
        "private-token",
        expected_dimensions=3,
    )

    with pytest.raises(EmbeddingError, match="HTTP 401") as error:
        provider.embed_query("a question")

    assert "private-token" not in str(error.value)


def test_cloudflare_embedding_includes_api_error_details(monkeypatch):
    def fail_request(*_args, **_kwargs):
        raise HTTPError(
            "https://example.test",
            400,
            "bad request",
            {},
            io.BytesIO(
                json.dumps(
                    {
                        "success": False,
                        "errors": [{"message": "Input exceeds model token limit"}],
                    }
                ).encode(),
            ),
        )

    monkeypatch.setattr(embeddings, "urlopen", fail_request)
    provider = CloudflareWorkersAIEmbeddings(
        "account-id",
        "private-token",
        expected_dimensions=3,
    )

    with pytest.raises(
        EmbeddingError,
        match="HTTP 400: Input exceeds model token limit",
    ):
        provider.embed_query("a question")


class _FakeCursor:
    def __init__(self, rows=()):
        self.rows = rows
        self.executed = []
        self.batch = []

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return None

    def execute(self, query, params=None):
        self.executed.append((query, params))

    def executemany(self, query, params):
        self.batch.append((query, params))

    def fetchall(self):
        return list(self.rows)


class _FakeConnection:
    def __init__(self, cursor):
        self._cursor = cursor

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return None

    def cursor(self):
        return self._cursor


def test_pgvector_similarity_search_filters_and_maps_chunk(monkeypatch):
    result_row = (
        "1234.5678:s0001:c0001",
        "1234.5678",
        "Paper",
        "Passage",
        "Results",
        2025,
        None,
        "main.tex",
        "text",
        None,
        0.91,
    )
    cursor = _FakeCursor([result_row])
    monkeypatch.setattr(vector_store, "register_vector", lambda _connection: None)
    store = PGVectorStore(
        "postgresql://unused",
        embedding_dimensions=3,
        connection_factory=lambda *_args: _FakeConnection(cursor),
    )

    results = store.similarity_search(
        [0.1, 0.2, 0.3],
        k=4,
        paper_id="1234.5678",
        year=2025,
    )

    query, parameters = cursor.executed[0]
    assert "paper_id = %s" in query
    assert "year = %s" in query
    assert parameters[0] == Vector([0.1, 0.2, 0.3])
    assert parameters[1:] == [
        "1234.5678",
        2025,
        Vector([0.1, 0.2, 0.3]),
        4,
    ]
    assert results[0].chunk == Chunk(
        chunk_id="1234.5678:s0001:c0001",
        paper_id="1234.5678",
        title="Paper",
        text="Passage",
        section="Results",
        year=2025,
        source_location="main.tex",
    )
    assert results[0].score == 0.91


def test_pgvector_upsert_checks_embedding_dimensions(monkeypatch):
    monkeypatch.setattr(vector_store, "register_vector", lambda _connection: None)
    store = PGVectorStore(
        "postgresql://unused",
        embedding_dimensions=3,
        connection_factory=lambda *_args: _FakeConnection(_FakeCursor()),
    )
    chunk = Chunk(
        chunk_id="chunk-1",
        paper_id="paper-1",
        title="Paper",
        text="Text",
        section="Intro",
    )

    with pytest.raises(ValueError, match="3 dimensions"):
        store.upsert([chunk], [[0.1, 0.2]])


def test_pgvector_upsert_adapts_embedding_as_vector(monkeypatch):
    cursor = _FakeCursor()
    monkeypatch.setattr(vector_store, "register_vector", lambda _connection: None)
    store = PGVectorStore(
        "postgresql://unused",
        embedding_dimensions=3,
        connection_factory=lambda *_args: _FakeConnection(cursor),
    )
    chunk = Chunk(
        chunk_id="chunk-1",
        paper_id="paper-1",
        title="Paper",
        text="Text",
        section="Intro",
    )

    store.upsert([chunk], [[0.1, 0.2, 0.3]])

    assert len(cursor.batch) == 1
    assert cursor.batch[0][1][0][-1] == Vector([0.1, 0.2, 0.3])


def test_pgvector_replace_all_truncates_before_inserting(monkeypatch):
    cursor = _FakeCursor()
    monkeypatch.setattr(vector_store, "register_vector", lambda _connection: None)
    store = PGVectorStore(
        "postgresql://unused",
        embedding_dimensions=3,
        connection_factory=lambda *_args: _FakeConnection(cursor),
    )
    chunk = Chunk(
        chunk_id="chunk-1",
        paper_id="paper-1",
        title="Paper",
        text="Text",
        section="Intro",
    )

    store.replace_all([chunk], [[0.1, 0.2, 0.3]])

    assert cursor.executed[0][0] == "TRUNCATE TABLE paper_chunks"
    assert len(cursor.batch) == 1
    assert "INSERT INTO paper_chunks" in cursor.batch[0][0]


def test_pgvector_replace_all_truncates_even_when_no_chunks_are_given(monkeypatch):
    cursor = _FakeCursor()
    monkeypatch.setattr(vector_store, "register_vector", lambda _connection: None)
    store = PGVectorStore(
        "postgresql://unused",
        embedding_dimensions=3,
        connection_factory=lambda *_args: _FakeConnection(cursor),
    )

    store.replace_all([], [])

    assert cursor.executed[0][0] == "TRUNCATE TABLE paper_chunks"
    assert not cursor.batch


def test_pgvector_initialization_creates_vector_and_text_indexes(monkeypatch):
    cursor = _FakeCursor()
    monkeypatch.setattr(vector_store, "register_vector", lambda _connection: None)
    store = PGVectorStore(
        "postgresql://unused",
        embedding_dimensions=3,
        connection_factory=lambda *_args: _FakeConnection(cursor),
    )

    store.initialize()

    statements = [query for query, _params in cursor.executed]
    assert statements[0] == "CREATE EXTENSION IF NOT EXISTS vector"
    assert any("embedding vector(3)" in query for query in statements)
    assert any("USING hnsw" in query for query in statements)
    assert any("USING gin" in query for query in statements)


def test_pgvector_full_text_search_applies_filters(monkeypatch):
    result_row = (
        "chunk-1",
        "paper-1",
        "Paper",
        "Pruning details",
        "Method",
        2025,
        None,
        "main.tex",
        "text",
        None,
        0.75,
    )
    cursor = _FakeCursor([result_row])
    monkeypatch.setattr(vector_store, "register_vector", lambda _connection: None)
    store = PGVectorStore(
        "postgresql://unused",
        embedding_dimensions=3,
        connection_factory=lambda *_args: _FakeConnection(cursor),
    )

    results = store.full_text_search(
        "pruning gaussian",
        paper_id="paper-1",
        section="Method",
        year=2025,
    )

    query, parameters = cursor.executed[0]
    assert "websearch_to_tsquery" in query
    assert "paper_id = %s" in query
    assert "section = %s" in query
    assert "year = %s" in query
    assert parameters == [
        "pruning gaussian",
        "pruning gaussian",
        "paper-1",
        "Method",
        2025,
        5,
    ]
    assert results[0].chunk.chunk_id == "chunk-1"


def test_pgvector_list_chunks_filters_metadata_and_maps_records(monkeypatch):
    cursor = _FakeCursor(
        [
            (
                "chunk-1",
                "paper-1",
                "Paper",
                "Results passage",
                "Results",
                2025,
                "Compression",
                "main.tex",
                "text",
                None,
            )
        ]
    )
    monkeypatch.setattr(vector_store, "register_vector", lambda _connection: None)
    store = PGVectorStore(
        "postgresql://unused",
        embedding_dimensions=3,
        connection_factory=lambda *_args: _FakeConnection(cursor),
    )

    chunks = store.list_chunks(paper_id="paper-1", year=2025, chunk_type="text")

    query, parameters = cursor.executed[0]
    assert "paper_id = %s" in query
    assert "year = %s" in query
    assert "chunk_type = %s" in query
    assert parameters == ["paper-1", 2025, "text"]
    assert chunks[0] == Chunk(
        chunk_id="chunk-1",
        paper_id="paper-1",
        title="Paper",
        text="Results passage",
        section="Results",
        year=2025,
        subsection="Compression",
        source_location="main.tex",
        chunk_type="text",
    )
