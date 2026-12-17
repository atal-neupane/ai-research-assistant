"""Download, parse, embed, and index one paper."""

import re
import shutil
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import urlopen

import arxiv
import psycopg

from ai_research_assistant.config import Settings
from ai_research_assistant.ingestion.chunker import PaperChunker
from ai_research_assistant.ingestion.parser import LatexPaperParser
from ai_research_assistant.retrieval.embeddings import (
    CloudflareWorkersAIEmbeddings,
    EmbeddingError,
)
from ai_research_assistant.retrieval.vector_store import PGVectorStore

_ARXIV_ID_RE = re.compile(r"(?:\d{4}\.\d{4,5}|[\w.-]+/\d{7})(?:v\d+)?")


class PaperIngestionError(RuntimeError):
    """Raised when a paper cannot be prepared and indexed."""


def index_paper(
    paper_id: str,
    title: str,
    publication_date: str,
    settings: Settings | None = None,
) -> int:
    """Fetch one arXiv paper and upsert its chunks into the vector store."""
    if not _ARXIV_ID_RE.fullmatch(paper_id):
        raise PaperIngestionError("Enter a valid arXiv ID.")

    settings = settings or Settings.from_env()
    if not settings.cloudflare_account_id:
        raise PaperIngestionError("CLOUDFLARE_ACCOUNT_ID is required to index papers.")
    if not settings.cloudflare_api_token:
        raise PaperIngestionError("CLOUDFLARE_API_TOKEN is required to index papers.")
    if not settings.database_url:
        raise PaperIngestionError("DATABASE_URL is required to index papers.")

    try:
        result = next(arxiv.Client().results(arxiv.Search(id_list=[paper_id])), None)
    except (arxiv.ArxivError, OSError) as error:
        raise PaperIngestionError(
            f"Could not retrieve arXiv paper {paper_id}: {error}"
        ) from error
    if result is None:
        raise PaperIngestionError(f"arXiv paper {paper_id} was not found.")

    source_url = result.source_url()
    if source_url is None:
        raise PaperIngestionError(f"arXiv paper {paper_id} has no LaTeX source.")

    year = _publication_year(publication_date)
    with TemporaryDirectory(prefix="paper-ingestion-") as temporary_dir:
        archive_path = Path(temporary_dir) / "source.tar.gz"
        try:
            with (
                urlopen(source_url, timeout=60) as response,
                archive_path.open("wb") as archive,
            ):
                shutil.copyfileobj(response, archive)
        except (URLError, OSError) as error:
            raise PaperIngestionError(
                f"Could not download the LaTeX source for {paper_id}: {error}"
            ) from error

        try:
            parsed_paper = LatexPaperParser().parse_archive(
                archive_path,
                paper_id,
                Path(temporary_dir) / "extracted",
                title_fallback=title,
                year=year,
            )
        except (OSError, ValueError, tarfile.TarError) as error:
            raise PaperIngestionError(
                f"Could not parse the LaTeX source for {paper_id}: {error}"
            ) from error

    chunks = PaperChunker().chunk_paper(parsed_paper)
    if not chunks:
        raise PaperIngestionError(
            f"No searchable text or tables were found in paper {paper_id}."
        )

    try:
        store = PGVectorStore(
            connection_string=settings.database_url,
            embedding_dimensions=settings.embedding_dimensions,
        )
        store.initialize()
        embeddings = CloudflareWorkersAIEmbeddings(
            account_id=settings.cloudflare_account_id,
            api_token=settings.cloudflare_api_token,
            model=settings.embedding_model,
            expected_dimensions=settings.embedding_dimensions,
        )
        vectors = embeddings.embed_documents([chunk.text for chunk in chunks])
        store.upsert(chunks, vectors)
    except (EmbeddingError, psycopg.Error, ValueError) as error:
        raise PaperIngestionError(
            f"Could not index paper {paper_id}: {error}"
        ) from error

    return len(chunks)


def _publication_year(publication_date: str) -> int | None:
    prefix = publication_date.strip()[:4]
    return int(prefix) if len(prefix) == 4 and prefix.isdecimal() else None
