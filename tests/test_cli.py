import pytest

from ai_research_assistant import cli
from ai_research_assistant.config import Settings
from ai_research_assistant.generation.answer import Answer, Citation


def test_ask_command_passes_question_and_filters(monkeypatch, capsys):
    settings = Settings(
        cloudflare_account_id="account",
        cloudflare_api_token="token",
        database_url="postgresql://db",
    )
    calls = []

    def fake_ask_question(question, actual_settings, **kwargs):
        calls.append((question, actual_settings, kwargs))
        return Answer(
            answer="It reports results.",
            citations=[
                Citation(
                    paper_id="paper-1",
                    title="A Paper",
                    section="Results",
                    source_id="P1",
                    chunk_id="paper-1:s0001:c0001",
                    quote="We report results.",
                )
            ],
            confidence="high",
            abstained=False,
        )

    monkeypatch.setattr(cli.Settings, "from_env", lambda: settings)
    monkeypatch.setattr(cli, "ask_question", fake_ask_question)

    cli.main(
        [
            "ask",
            "What were the results?",
            "-k",
            "3",
            "--candidate-k",
            "8",
            "--paper-id",
            "paper-1",
            "--section",
            "Results",
            "--year",
            "2025",
        ]
    )

    assert calls == [
        (
            "What were the results?",
            settings,
            {
                "k": 3,
                "candidate_k": 8,
                "paper_id": "paper-1",
                "section": "Results",
                "year": 2025,
            },
        )
    ]
    output = capsys.readouterr().out
    assert "It reports results." in output
    assert "Confidence: high" in output
    assert '[P1] A Paper (paper-1), Results: "We report results."' in output


def test_ask_question_requires_cloudflare_and_database_settings():
    with pytest.raises(RuntimeError, match="CLOUDFLARE_ACCOUNT_ID is required"):
        cli.ask_question("Question?", Settings())
