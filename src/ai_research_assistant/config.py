"""Application configuration."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True, slots=True)
class Settings:
    """Settings shared by ingestion and retrieval components."""

    data_dir: str = "data"
    manifest_path: str = "manifest.csv"
    embedding_model: str = "@cf/baai/bge-m3"
    reranker_model: str = "@cf/baai/bge-reranker-base"
    generation_model: str = "@cf/meta/llama-3.3-70b-instruct-fp8-fast"
    cloudflare_account_id: str | None = None
    cloudflare_api_token: str | None = None
    database_url: str | None = None
    embedding_dimensions: int = 1024

    @classmethod
    def from_env(cls) -> Settings:
        """Load settings from the project .env file and process environment."""
        project_root = Path(__file__).resolve().parents[2]
        load_dotenv(project_root / ".env")

        return cls(
            data_dir=os.getenv("DATA_DIR", "data"),
            manifest_path=os.getenv("MANIFEST_PATH", "manifest.csv"),
            embedding_model=os.getenv(
                "CLOUDFLARE_EMBEDDING_MODEL",
                "@cf/baai/bge-m3",
            ),
            reranker_model=os.getenv(
                "CLOUDFLARE_RERANKER_MODEL",
                "@cf/baai/bge-reranker-base",
            ),
            generation_model=os.getenv(
                "CLOUDFLARE_GENERATION_MODEL",
                "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
            ),
            cloudflare_account_id=os.getenv("CLOUDFLARE_ACCOUNT_ID"),
            cloudflare_api_token=os.getenv("CLOUDFLARE_API_TOKEN"),
            database_url=os.getenv("DATABASE_URL"),
            embedding_dimensions=int(os.getenv("EMBEDDING_DIMENSIONS", "1024")),
        )
