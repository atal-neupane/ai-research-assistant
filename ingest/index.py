"""Embed the generated chunks and upsert them into PostgreSQL/PGVector."""

import json
from pathlib import Path

from ai_research_assistant.config import Settings
from ai_research_assistant.ingestion.models import Chunk
from ai_research_assistant.retrieval.embeddings import CloudflareWorkersAIEmbeddings
from ai_research_assistant.retrieval.vector_store import PGVectorStore


def main() -> None:
    project_dir = Path(__file__).resolve().parent.parent
    settings = Settings.from_env()
    chunks_path = project_dir / settings.data_dir / "chunks.jsonl"

    if not settings.cloudflare_account_id:
        raise RuntimeError("CLOUDFLARE_ACCOUNT_ID is required")
    if not settings.cloudflare_api_token:
        raise RuntimeError("CLOUDFLARE_API_TOKEN is required")
    if not settings.database_url:
        raise RuntimeError("DATABASE_URL is required")
    if not chunks_path.is_file():
        raise FileNotFoundError(
            f"Chunk file not found: {chunks_path}. Run `make parse-papers` first."
        )

    chunks = [
        Chunk(**json.loads(line))
        for line in chunks_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not chunks:
        raise ValueError(f"No chunks found in {chunks_path}")

    embeddings = CloudflareWorkersAIEmbeddings(
        account_id=settings.cloudflare_account_id,
        api_token=settings.cloudflare_api_token,
        model=settings.embedding_model,
        expected_dimensions=settings.embedding_dimensions,
    )
    store = PGVectorStore(
        connection_string=settings.database_url,
        embedding_dimensions=settings.embedding_dimensions,
    )

    store.initialize()
    vectors = embeddings.embed_documents([chunk.text for chunk in chunks])
    store.replace_all(chunks, vectors)
    print(f"Indexed {len(chunks)} chunks into PostgreSQL/PGVector.")


if __name__ == "__main__":
    main()
