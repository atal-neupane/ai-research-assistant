import io
import json
from urllib.error import HTTPError

import pytest

from ai_research_assistant.ingestion.models import Chunk
from ai_research_assistant.retrieval import reranker as reranker_module
from ai_research_assistant.retrieval.reranker import (
    CloudflareWorkersAIReranker,
    RerankerError,
)
from ai_research_assistant.retrieval.search import HybridSearchResult


class _Response:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return None

    def read(self):
        return self.payload


def _result(chunk_id: str, fused_score: float) -> HybridSearchResult:
    return HybridSearchResult(
        chunk=Chunk(
            chunk_id=chunk_id,
            paper_id="paper-1",
            title=f"Title {chunk_id}",
            text=f"Passage {chunk_id}",
            section="Results",
            subsection="Compression",
        ),
        score=fused_score,
        vector_rank=1,
        full_text_rank=1,
    )


def test_cloudflare_reranker_sorts_and_preserves_fusion_scores(monkeypatch):
    requests = []

    def fake_urlopen(request, timeout):
        requests.append((request, timeout))
        return _Response(
            {
                "success": True,
                "result": {
                    "response": [
                        {"id": 0, "score": 0.2},
                        {"id": 1, "score": 0.9},
                    ]
                },
            }
        )

    monkeypatch.setattr(reranker_module, "urlopen", fake_urlopen)
    reranker = CloudflareWorkersAIReranker("account", "token")
    original = [_result("first", 0.03), _result("second", 0.02)]

    results = reranker.rerank("Which method compresses best?", original, top_k=1)

    assert len(results) == 1
    assert results[0].chunk.chunk_id == "second"
    assert results[0].reranker_score == 0.9
    assert results[0].score == 0.02
    assert original[1].reranker_score is None

    request, timeout = requests[0]
    payload = json.loads(request.data)
    assert payload["query"] == "Which method compresses best?"
    assert payload["top_k"] == 2
    assert "Title: Title first" in payload["contexts"][0]["text"]
    assert "Section: Results" in payload["contexts"][0]["text"]
    assert "Subsection: Compression" in payload["contexts"][0]["text"]
    assert request.full_url.endswith("/ai/run/@cf/baai/bge-reranker-base")
    assert request.get_header("Authorization") == "Bearer token"
    assert timeout == 30


def test_cloudflare_reranker_returns_empty_without_api_call(monkeypatch):
    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("Should not call API for empty results")

    monkeypatch.setattr(reranker_module, "urlopen", fail_if_called)

    assert CloudflareWorkersAIReranker("account", "token").rerank("query", []) == []


def test_cloudflare_reranker_rejects_incomplete_response(monkeypatch):
    monkeypatch.setattr(
        reranker_module,
        "urlopen",
        lambda *_args, **_kwargs: _Response(
            {"success": True, "result": {"response": [{"id": 0, "score": 0.9}]}}
        ),
    )

    with pytest.raises(RerankerError, match="different number of passages"):
        CloudflareWorkersAIReranker("account", "token").rerank(
            "query",
            [_result("first", 0.03), _result("second", 0.02)],
        )


def test_cloudflare_reranker_does_not_expose_token_on_http_error(monkeypatch):
    def fail_request(*_args, **_kwargs):
        raise HTTPError(
            "https://example.test",
            401,
            "unauthorized",
            {},
            io.BytesIO(b""),
        )

    monkeypatch.setattr(reranker_module, "urlopen", fail_request)

    with pytest.raises(RerankerError, match="HTTP 401") as error:
        CloudflareWorkersAIReranker("account", "private-token").rerank(
            "query",
            [_result("first", 0.03)],
        )

    assert "private-token" not in str(error.value)
