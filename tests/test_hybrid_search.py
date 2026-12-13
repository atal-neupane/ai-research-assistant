import pytest

from ai_research_assistant.ingestion.models import Chunk
from ai_research_assistant.retrieval.search import HybridSearcher
from ai_research_assistant.retrieval.vector_store import SearchResult


def _result(chunk_id: str, score: float = 1.0) -> SearchResult:
    return SearchResult(
        chunk=Chunk(
            chunk_id=chunk_id,
            paper_id="paper-1",
            title=f"Paper for {chunk_id}",
            text=f"Text for {chunk_id}",
            section="Results",
            year=2025,
        ),
        score=score,
    )


class _FakeEmbeddings:
    def __init__(self):
        self.queries = []

    def embed_query(self, text):
        self.queries.append(text)
        return [0.1, 0.2]

    def embed_documents(self, _texts):
        raise AssertionError("Document embedding should not be used by search")


class _FakeStore:
    def __init__(self, vector_results, full_text_results):
        self.vector_results = vector_results
        self.full_text_results = full_text_results
        self.vector_calls = []
        self.full_text_calls = []

    def similarity_search(self, query_embedding, **filters):
        self.vector_calls.append((query_embedding, filters))
        return self.vector_results

    def full_text_search(self, query, **filters):
        self.full_text_calls.append((query, filters))
        return self.full_text_results


class _FakeReranker:
    def __init__(self):
        self.calls = []

    def rerank(self, query, results, top_k=None):
        self.calls.append((query, results, top_k))
        return list(reversed(results))[:top_k]


def test_hybrid_search_fuses_rankings_and_deduplicates_chunks():
    embeddings = _FakeEmbeddings()
    store = _FakeStore(
        [_result("shared"), _result("dense-only")],
        [_result("shared"), _result("text-only")],
    )

    results = HybridSearcher(embeddings, store).search(
        "best fps",
        k=3,
        candidate_k=7,
        paper_id="paper-1",
        section="Results",
        year=2025,
    )

    assert [result.chunk.chunk_id for result in results] == [
        "shared",
        "dense-only",
        "text-only",
    ]
    assert results[0].vector_rank == 1
    assert results[0].full_text_rank == 1
    assert results[0].score == pytest.approx(2 / 61)
    assert results[1].vector_rank == 2
    assert results[1].full_text_rank is None
    assert results[1].score == pytest.approx(1 / 62)
    assert results[2].vector_rank is None
    assert results[2].full_text_rank == 2
    assert results[2].score == pytest.approx(1 / 62)
    assert embeddings.queries == ["best fps"]
    assert store.vector_calls == [
        (
            [0.1, 0.2],
            {
                "k": 7,
                "paper_id": "paper-1",
                "section": "Results",
                "year": 2025,
            },
        )
    ]
    assert store.full_text_calls == [
        (
            "best fps",
            {
                "k": 7,
                "paper_id": "paper-1",
                "section": "Results",
                "year": 2025,
            },
        )
    ]


def test_hybrid_search_uses_default_candidate_count_and_rrf_order():
    store = _FakeStore(
        [_result("a"), _result("b")],
        [_result("b"), _result("a")],
    )
    searcher = HybridSearcher(_FakeEmbeddings(), store, rrf_constant=10)

    results = searcher.search("query", k=2)

    assert store.vector_calls[0][1]["k"] == 4
    assert [result.chunk.chunk_id for result in results] == ["a", "b"]
    assert results[0].score == pytest.approx(1 / 11 + 1 / 12)
    assert results[1].score == pytest.approx(1 / 12 + 1 / 11)


@pytest.mark.parametrize(
    ("query", "k", "candidate_k", "message"),
    [
        ("  ", 5, None, "Query must not be empty"),
        ("query", 0, None, "k must be greater than zero"),
        ("query", 5, 4, "candidate_k must be greater than or equal to k"),
    ],
)
def test_hybrid_search_rejects_invalid_parameters(
    query,
    k,
    candidate_k,
    message,
):
    with pytest.raises(ValueError, match=message):
        HybridSearcher(_FakeEmbeddings(), _FakeStore([], [])).search(
            query,
            k=k,
            candidate_k=candidate_k,
        )


def test_hybrid_search_rejects_nonpositive_rrf_constant():
    with pytest.raises(ValueError, match="rrf_constant must be greater than zero"):
        HybridSearcher(_FakeEmbeddings(), _FakeStore([], []), rrf_constant=0)


def test_hybrid_search_applies_optional_reranker_after_fusion():
    store = _FakeStore([_result("vector")], [_result("text")])
    reranker = _FakeReranker()
    searcher = HybridSearcher(_FakeEmbeddings(), store, reranker=reranker)

    results = searcher.search("query", k=1, candidate_k=2)

    assert len(reranker.calls) == 1
    query, fused_results, top_k = reranker.calls[0]
    assert query == "query"
    assert {result.chunk.chunk_id for result in fused_results} == {"vector", "text"}
    assert top_k == 1
    assert [result.chunk.chunk_id for result in results] == ["text"]
