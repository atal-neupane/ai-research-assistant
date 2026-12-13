"""Passage reranking with Cloudflare Workers AI."""

import json
import math
from collections.abc import Sequence
from dataclasses import replace
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from ai_research_assistant.retrieval.search import HybridSearchResult


class RerankerError(RuntimeError):
    """Raised when a reranking provider cannot return valid scores."""


class CloudflareWorkersAIReranker:
    """Rerank passages using Cloudflare's BGE reranker model."""

    _API_URL = "https://api.cloudflare.com/client/v4/accounts"

    def __init__(
        self,
        account_id: str,
        api_token: str,
        model: str = "@cf/baai/bge-reranker-base",
        timeout: float = 30,
    ) -> None:
        if not account_id.strip():
            raise ValueError("Cloudflare account ID must not be empty")
        if not api_token.strip():
            raise ValueError("Cloudflare API token must not be empty")
        if not model.strip():
            raise ValueError("Reranker model must not be empty")
        if timeout <= 0:
            raise ValueError("timeout must be greater than zero")

        self.timeout = timeout
        self._api_token = api_token
        self._url = (
            f"{self._API_URL}/{quote(account_id, safe='')}/ai/run/"
            f"{quote(model, safe='@/')}"
        )

    def rerank(
        self,
        query: str,
        results: list[HybridSearchResult],
        top_k: int | None = None,
    ) -> list[HybridSearchResult]:
        """Score and reorder fused search results."""
        if not query.strip():
            raise ValueError("Query must not be empty")
        if top_k is not None and top_k < 1:
            raise ValueError("top_k must be greater than zero")
        if not results:
            return []

        payload = self._score(query, results)
        scored_results = [
            replace(results[index], reranker_score=score) for index, score in payload
        ]
        scored_results.sort(
            key=lambda result: (
                -result.reranker_score,
                -result.score,
                result.chunk.chunk_id,
            )
        )
        return scored_results[:top_k] if top_k is not None else scored_results

    def _score(
        self,
        query: str,
        results: Sequence[HybridSearchResult],
    ) -> list[tuple[int, float]]:
        contexts = [
            {
                "text": "\n".join(
                    part
                    for part in (
                        f"Title: {result.chunk.title}",
                        f"Section: {result.chunk.section}",
                        (
                            f"Subsection: {result.chunk.subsection}"
                            if result.chunk.subsection
                            else ""
                        ),
                        result.chunk.text,
                    )
                    if part
                )
            }
            for result in results
        ]
        body = json.dumps(
            {
                "query": query,
                "contexts": contexts,
                "top_k": len(contexts),
            }
        ).encode("utf-8")
        request = Request(
            self._url,
            data=body,
            headers={
                "Authorization": f"Bearer {self._api_token}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            raise RerankerError(
                f"Cloudflare reranking request failed with HTTP {error.code}"
            ) from None
        except URLError as error:
            raise RerankerError(
                f"Could not reach Cloudflare reranking API: {error.reason}"
            ) from None
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise RerankerError("Cloudflare returned invalid JSON") from error

        if not isinstance(payload, dict) or not payload.get("success", False):
            raise RerankerError("Cloudflare reranking request was not successful")

        try:
            ranked_contexts = payload["result"]["response"]
        except (KeyError, TypeError) as error:
            raise RerankerError(
                "Cloudflare response is missing result.response"
            ) from error
        if not isinstance(ranked_contexts, list):
            raise RerankerError("Cloudflare returned an invalid reranking response")

        scores: list[tuple[int, float]] = []
        seen_ids: set[int] = set()
        for item in ranked_contexts:
            if not isinstance(item, dict):
                raise RerankerError("Cloudflare returned an invalid reranking item")
            try:
                context_id = item["id"]
                score = float(item["score"])
            except (KeyError, TypeError, ValueError) as error:
                raise RerankerError(
                    "Cloudflare reranking item is missing a valid id or score"
                ) from error
            if (
                isinstance(context_id, bool)
                or not isinstance(context_id, int)
                or context_id < 0
                or context_id >= len(results)
                or context_id in seen_ids
                or not math.isfinite(score)
            ):
                raise RerankerError("Cloudflare returned invalid reranking scores")
            seen_ids.add(context_id)
            scores.append((context_id, score))

        if seen_ids != set(range(len(results))):
            raise RerankerError(
                "Cloudflare returned scores for a different number of passages"
            )
        return scores
