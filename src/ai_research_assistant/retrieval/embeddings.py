"""Embedding provider interfaces and Cloudflare Workers AI client."""

import json
import math
from collections.abc import Sequence
from typing import Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen


class EmbeddingError(RuntimeError):
    """Raised when an embedding provider cannot return valid vectors."""


class EmbeddingProvider(Protocol):
    """Interface used by document indexing and query retrieval."""

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one embedding vector per input document."""

    def embed_query(self, text: str) -> list[float]:
        """Return the embedding vector for one query."""


class CloudflareWorkersAIEmbeddings:
    """Generate embeddings through Cloudflare's Workers AI REST API."""

    _API_URL = "https://api.cloudflare.com/client/v4/accounts"

    def __init__(
        self,
        account_id: str,
        api_token: str,
        model: str = "@cf/baai/bge-m3",
        batch_size: int = 32,
        expected_dimensions: int = 1024,
        timeout: float = 30,
    ) -> None:
        if not account_id.strip():
            raise ValueError("Cloudflare account ID must not be empty")
        if not api_token.strip():
            raise ValueError("Cloudflare API token must not be empty")
        if not model.strip():
            raise ValueError("Embedding model must not be empty")
        if batch_size < 1:
            raise ValueError("batch_size must be greater than zero")
        if expected_dimensions < 1:
            raise ValueError("expected_dimensions must be greater than zero")
        if timeout <= 0:
            raise ValueError("timeout must be greater than zero")

        self.model = model
        self.batch_size = batch_size
        self.expected_dimensions = expected_dimensions
        self.timeout = timeout
        self._api_token = api_token
        self._url = (
            f"{self._API_URL}/{quote(account_id, safe='')}/ai/run/"
            f"{quote(model, safe='@/')}"
        )

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed texts in ordered batches using the Cloudflare API."""
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Embedding input texts must be non-empty strings")

        embeddings: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            embeddings.extend(self._embed_batch_with_context_fallback(batch))
        return embeddings

    def embed_query(self, text: str) -> list[float]:
        """Embed a single non-empty query."""
        return self.embed_documents([text])[0]

    def _embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        body = json.dumps({"text": list(texts)}).encode("utf-8")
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
            details = self._http_error_details(error)
            suffix = f": {details}" if details else ""
            raise EmbeddingError(
                f"Cloudflare embedding request failed with HTTP {error.code}{suffix}"
            ) from None
        except URLError as error:
            raise EmbeddingError(
                f"Could not reach Cloudflare embedding API: {error.reason}"
            ) from None
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise EmbeddingError("Cloudflare returned invalid JSON") from error

        if not isinstance(payload, dict):
            raise EmbeddingError("Cloudflare returned an invalid response object")
        if not payload.get("success", False):
            raise EmbeddingError("Cloudflare embedding request was not successful")

        try:
            raw_embeddings = payload["result"]["data"]
        except (KeyError, TypeError) as error:
            raise EmbeddingError(
                "Cloudflare response is missing result.data embeddings"
            ) from error

        if not isinstance(raw_embeddings, list) or len(raw_embeddings) != len(texts):
            raise EmbeddingError(
                "Cloudflare returned a different number of embeddings than inputs"
            )

        return [self._validate_embedding(embedding) for embedding in raw_embeddings]

    def _embed_batch_with_context_fallback(
        self,
        texts: Sequence[str],
    ) -> list[list[float]]:
        try:
            return self._embed_batch(texts)
        except EmbeddingError as error:
            if "Max context reached" not in str(error) or len(texts) == 1:
                raise

            midpoint = len(texts) // 2
            return self._embed_batch_with_context_fallback(
                texts[:midpoint]
            ) + self._embed_batch_with_context_fallback(texts[midpoint:])

    @staticmethod
    def _http_error_details(error: HTTPError) -> str:
        try:
            payload = json.loads(error.read().decode("utf-8"))
        except UnicodeDecodeError, json.JSONDecodeError:
            return ""
        if not isinstance(payload, dict):
            return ""
        errors = payload.get("errors")
        if not isinstance(errors, list):
            return ""
        messages = [
            item["message"].strip()
            for item in errors
            if isinstance(item, dict)
            and isinstance(item.get("message"), str)
            and item["message"].strip()
        ]
        return "; ".join(messages)[:500]

    def _validate_embedding(self, embedding: object) -> list[float]:
        if not isinstance(embedding, list):
            raise EmbeddingError("Cloudflare returned an invalid embedding vector")
        if len(embedding) != self.expected_dimensions:
            raise EmbeddingError(
                f"Expected {self.expected_dimensions}-dimensional embeddings, "
                f"received {len(embedding)} dimensions"
            )
        try:
            vector = [float(value) for value in embedding]
        except (TypeError, ValueError) as error:
            raise EmbeddingError("Embedding contains a non-numeric value") from error
        if not all(math.isfinite(value) for value in vector):
            raise EmbeddingError("Embedding contains a non-finite value")
        return vector
