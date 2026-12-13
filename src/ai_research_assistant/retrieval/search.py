"""Hybrid retrieval and reciprocal-rank fusion."""

from dataclasses import dataclass
from typing import Literal, Protocol

from ai_research_assistant.ingestion.models import Chunk
from ai_research_assistant.retrieval.embeddings import EmbeddingProvider
from ai_research_assistant.retrieval.vector_store import SearchResult, VectorStore


@dataclass(frozen=True, slots=True)
class HybridSearchResult:
    """A fused search result with the rank contributed by each retriever."""

    chunk: Chunk
    score: float
    vector_rank: int | None
    full_text_rank: int | None
    reranker_score: float | None = None


class Reranker(Protocol):
    """Rerank fused passages for a query."""

    def rerank(
        self,
        query: str,
        results: list[HybridSearchResult],
        top_k: int | None = None,
    ) -> list[HybridSearchResult]:
        """Return passages ordered by query relevance."""


@dataclass(slots=True)
class _FusionEntry:
    chunk: Chunk
    score: float = 0.0
    vector_rank: int | None = None
    full_text_rank: int | None = None


class HybridSearcher:
    """Retrieve relevant passages with dense and full-text search."""

    def __init__(
        self,
        embeddings: EmbeddingProvider,
        vector_store: VectorStore,
        rrf_constant: int = 60,
        reranker: Reranker | None = None,
    ) -> None:
        if rrf_constant < 1:
            raise ValueError("rrf_constant must be greater than zero")
        self.embeddings = embeddings
        self.vector_store = vector_store
        self.rrf_constant = rrf_constant
        self.reranker = reranker

    def search(
        self,
        query: str,
        k: int = 5,
        candidate_k: int | None = None,
        paper_id: str | None = None,
        section: str | None = None,
        year: int | None = None,
    ) -> list[HybridSearchResult]:
        """Return top-k passages after reciprocal-rank fusion."""
        if not query.strip():
            raise ValueError("Query must not be empty")
        if k < 1:
            raise ValueError("k must be greater than zero")
        if candidate_k is None:
            candidate_k = max(k * 2, k)
        if candidate_k < k:
            raise ValueError("candidate_k must be greater than or equal to k")

        query_embedding = self.embeddings.embed_query(query)
        vector_results = self.vector_store.similarity_search(
            query_embedding,
            k=candidate_k,
            paper_id=paper_id,
            section=section,
            year=year,
        )
        full_text_results = self.vector_store.full_text_search(
            query,
            k=candidate_k,
            paper_id=paper_id,
            section=section,
            year=year,
        )

        fused: dict[str, _FusionEntry] = {}
        self._accumulate(fused, vector_results, "vector_rank")
        self._accumulate(fused, full_text_results, "full_text_rank")

        results = [
            HybridSearchResult(
                chunk=entry.chunk,
                score=entry.score,
                vector_rank=entry.vector_rank,
                full_text_rank=entry.full_text_rank,
            )
            for entry in fused.values()
        ]
        results.sort(
            key=lambda result: (
                -result.score,
                result.vector_rank if result.vector_rank is not None else float("inf"),
                result.full_text_rank
                if result.full_text_rank is not None
                else float("inf"),
                result.chunk.chunk_id,
            )
        )
        if self.reranker is not None:
            return self.reranker.rerank(query, results, top_k=k)
        return results[:k]

    def _accumulate(
        self,
        fused: dict[str, _FusionEntry],
        results: list[SearchResult],
        rank_field: Literal["vector_rank", "full_text_rank"],
    ) -> None:
        for rank, result in enumerate(results, start=1):
            entry = fused.get(result.chunk.chunk_id)
            if entry is None:
                entry = _FusionEntry(chunk=result.chunk)
                fused[result.chunk.chunk_id] = entry
            entry.score += 1 / (self.rrf_constant + rank)
            if rank_field == "vector_rank":
                entry.vector_rank = rank
            else:
                entry.full_text_rank = rank
