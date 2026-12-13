import json

from ai_research_assistant.generation import llm
from ai_research_assistant.generation.llm import CloudflareWorkersAIChatModel


class _Response:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return None

    def read(self):
        return self.payload


def test_cloudflare_chat_model_requests_json_mode(monkeypatch):
    requests = []

    def fake_urlopen(request, timeout):
        requests.append((request, timeout))
        return _Response(
            {
                "success": True,
                "result": {
                    "response": {
                        "answer": "Grounded.",
                        "citations": [],
                        "confidence": "low",
                        "abstained": True,
                    }
                },
            }
        )

    monkeypatch.setattr(llm, "urlopen", fake_urlopen)
    model = CloudflareWorkersAIChatModel("account", "token")

    response = model.generate("System prompt", "Question and context")

    assert json.loads(response)["abstained"] is True
    request, timeout = requests[0]
    payload = json.loads(request.data)
    assert payload["messages"] == [
        {"role": "system", "content": "System prompt"},
        {"role": "user", "content": "Question and context"},
    ]
    assert payload["response_format"]["type"] == "json_schema"
    assert payload["response_format"]["json_schema"]["required"] == [
        "answer",
        "citations",
        "confidence",
        "abstained",
    ]
    assert payload["temperature"] == 0
    assert request.full_url.endswith("/ai/run/@cf/meta/llama-3.3-70b-instruct-fp8-fast")
    assert request.get_header("Authorization") == "Bearer token"
    assert timeout == 60
