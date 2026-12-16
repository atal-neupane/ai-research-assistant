"""Language model interfaces and Cloudflare Workers AI client."""

import json
from typing import ClassVar, Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen


class LanguageModelError(RuntimeError):
    """Raised when a language model request fails."""


class LanguageModel(Protocol):
    """Interface for structured language-model responses."""

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Return a model response for the supplied prompts."""


class CloudflareWorkersAIChatModel:
    """Generate structured responses through Cloudflare Workers AI."""

    _API_URL: ClassVar[str] = "https://api.cloudflare.com/client/v4/accounts"
    _ANSWER_SCHEMA: ClassVar[dict[str, object]] = {
        "type": "object",
        "properties": {
            "answer": {"type": "string"},
            "citations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "source_id": {"type": "string"},
                        "quote": {"type": "string"},
                    },
                    "required": ["source_id", "quote"],
                    "additionalProperties": False,
                },
            },
            "confidence": {
                "type": "string",
                "enum": ["high", "medium", "low"],
            },
            "abstained": {"type": "boolean"},
        },
        "required": ["answer", "citations", "confidence", "abstained"],
        "additionalProperties": False,
    }

    def __init__(
        self,
        account_id: str,
        api_token: str,
        model: str = "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
        timeout: float = 60,
        max_tokens: int = 1200,
    ) -> None:
        if not account_id.strip():
            raise ValueError("Cloudflare account ID must not be empty")
        if not api_token.strip():
            raise ValueError("Cloudflare API token must not be empty")
        if not model.strip():
            raise ValueError("Generation model must not be empty")
        if timeout <= 0:
            raise ValueError("timeout must be greater than zero")
        if max_tokens < 1:
            raise ValueError("max_tokens must be greater than zero")

        self.timeout = timeout
        self.max_tokens = max_tokens
        self._api_token = api_token
        self._url = (
            f"{self._API_URL}/{quote(account_id, safe='')}/ai/run/"
            f"{quote(model, safe='@/')}"
        )

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Request a non-streaming JSON-mode response."""
        return self.generate_structured(
            system_prompt,
            user_prompt,
            self._ANSWER_SCHEMA,
        )

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, object],
    ) -> str:
        """Request a non-streaming response constrained by a JSON schema."""
        body = json.dumps(
            {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": schema,
                },
                "max_tokens": self.max_tokens,
                "temperature": 0,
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
            raise LanguageModelError(
                f"Cloudflare generation request failed with HTTP {error.code}"
            ) from None
        except URLError as error:
            raise LanguageModelError(
                f"Could not reach Cloudflare generation API: {error.reason}"
            ) from None
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise LanguageModelError("Cloudflare returned invalid JSON") from error

        if not isinstance(payload, dict) or not payload.get("success", False):
            raise LanguageModelError("Cloudflare generation request was not successful")

        try:
            generated = payload["result"]["response"]
        except (KeyError, TypeError) as error:
            raise LanguageModelError(
                "Cloudflare response is missing result.response"
            ) from error

        if isinstance(generated, str):
            return generated
        if isinstance(generated, dict):
            return json.dumps(generated, ensure_ascii=False)
        raise LanguageModelError("Cloudflare returned an invalid generated response")
