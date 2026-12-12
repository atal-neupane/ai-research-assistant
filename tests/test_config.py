from ai_research_assistant.config import Settings


def test_from_env_reads_project_dotenv_and_preserves_process_environment(
    tmp_path,
    monkeypatch,
):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "CLOUDFLARE_ACCOUNT_ID=from-file\n"
        "CLOUDFLARE_API_TOKEN=file-token\n"
        "DATABASE_URL=postgresql://from-file\n"
        "EMBEDDING_DIMENSIONS=3\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "ai_research_assistant.config.Path.resolve",
        lambda _path: tmp_path / "src/ai_research_assistant/config.py",
    )
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "from-process")

    settings = Settings.from_env()

    assert settings.cloudflare_account_id == "from-process"
    assert settings.cloudflare_api_token == "file-token"
    assert settings.database_url == "postgresql://from-file"
    assert settings.embedding_dimensions == 3
