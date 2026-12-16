"""PostgreSQL/PGVector storage for citation-aware chunks."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg import Connection, connect

from ai_research_assistant.ingestion.models import Chunk

_UPSERT_CHUNKS_SQL = """
    INSERT INTO paper_chunks (
        chunk_id, paper_id, title, text, section, year,
        subsection, source_location, chunk_type, table_label,
        embedding
    )
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    ON CONFLICT (chunk_id) DO UPDATE SET
        paper_id = EXCLUDED.paper_id,
        title = EXCLUDED.title,
        text = EXCLUDED.text,
        section = EXCLUDED.section,
        year = EXCLUDED.year,
        subsection = EXCLUDED.subsection,
        source_location = EXCLUDED.source_location,
        chunk_type = EXCLUDED.chunk_type,
        table_label = EXCLUDED.table_label,
        embedding = EXCLUDED.embedding
"""


@dataclass(frozen=True, slots=True)
class SearchResult:
    """A chunk returned by a vector or full-text search."""

    chunk: Chunk
    score: float


class VectorStore(Protocol):
    """Storage interface used by indexing and retrieval."""

    def initialize(self) -> None:
        """Create required database extensions, tables, and indexes."""

    def upsert(
        self,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]],
    ) -> None:
        """Insert or update chunks and their embeddings."""

    def replace_all(
        self,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]],
    ) -> None:
        """Replace all stored chunks and embeddings with the given data."""

    def similarity_search(
        self,
        query_embedding: Sequence[float],
        k: int = 5,
        paper_id: str | None = None,
        section: str | None = None,
        year: int | None = None,
    ) -> list[SearchResult]:
        """Return nearest chunks, optionally filtered by metadata."""

    def full_text_search(
        self,
        query: str,
        k: int = 5,
        paper_id: str | None = None,
        section: str | None = None,
        year: int | None = None,
    ) -> list[SearchResult]:
        """Return full-text matches, optionally filtered by metadata."""

    def list_chunks(
        self,
        paper_id: str | None = None,
        year: int | None = None,
        chunk_type: str | None = None,
    ) -> list[Chunk]:
        """List indexed chunks, optionally filtered by metadata."""


class PGVectorStore:
    """Persistent vector and full-text store backed by PostgreSQL."""

    def __init__(
        self,
        connection_string: str,
        embedding_dimensions: int = 1024,
        connection_factory: Callable[..., Connection] | None = None,
    ) -> None:
        if not connection_string.strip():
            raise ValueError("PostgreSQL connection string must not be empty")
        if embedding_dimensions < 1:
            raise ValueError("embedding_dimensions must be greater than zero")
        self.embedding_dimensions = embedding_dimensions
        self._connection_factory = connection_factory or connect
        self._connection_string = connection_string

    def _connection(self) -> Connection:
        connection = self._connection_factory(self._connection_string)
        register_vector(connection)
        return connection

    def initialize(self) -> None:
        """Create the vector extension, chunk table, and search indexes."""
        with self._connection() as connection, connection.cursor() as cursor:
            cursor.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cursor.execute(
                f"""
                    CREATE TABLE IF NOT EXISTS paper_chunks (
                        chunk_id TEXT PRIMARY KEY,
                        paper_id TEXT NOT NULL,
                        title TEXT NOT NULL,
                        text TEXT NOT NULL,
                        section TEXT NOT NULL,
                        year INTEGER,
                        subsection TEXT,
                        source_location TEXT,
                        chunk_type TEXT NOT NULL,
                        table_label TEXT,
                        embedding vector({self.embedding_dimensions}) NOT NULL,
                        search_vector TSVECTOR GENERATED ALWAYS AS (
                            to_tsvector(
                                'english',
                                coalesce(title, '') || ' ' ||
                                coalesce(section, '') || ' ' ||
                                coalesce(subsection, '') || ' ' ||
                                coalesce(text, '')
                            )
                        ) STORED
                    )
                    """
            )
            cursor.execute(
                """
                    CREATE INDEX IF NOT EXISTS paper_chunks_embedding_hnsw_idx
                    ON paper_chunks USING hnsw (embedding vector_cosine_ops)
                    """
            )
            cursor.execute(
                """
                    CREATE INDEX IF NOT EXISTS paper_chunks_search_gin_idx
                    ON paper_chunks USING gin (search_vector)
                    """
            )

    def upsert(
        self,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]],
    ) -> None:
        """Insert or update chunks and their embeddings atomically."""
        rows = self._prepare_rows(chunks, embeddings)
        if not rows:
            return

        with self._connection() as connection, connection.cursor() as cursor:
            cursor.executemany(_UPSERT_CHUNKS_SQL, rows)

    def replace_all(
        self,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]],
    ) -> None:
        """Atomically replace every stored chunk and embedding."""
        rows = self._prepare_rows(chunks, embeddings)
        with self._connection() as connection, connection.cursor() as cursor:
            cursor.execute("TRUNCATE TABLE paper_chunks")
            if rows:
                cursor.executemany(_UPSERT_CHUNKS_SQL, rows)

    def _prepare_rows(
        self,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]],
    ) -> list[tuple[object, ...]]:
        if len(chunks) != len(embeddings):
            raise ValueError("Each chunk must have exactly one embedding")

        rows: list[tuple[object, ...]] = []
        for chunk, embedding in zip(chunks, embeddings, strict=True):
            if len(embedding) != self.embedding_dimensions:
                raise ValueError(
                    f"Embedding for {chunk.chunk_id} must have "
                    f"{self.embedding_dimensions} dimensions"
                )
            rows.append(
                (
                    chunk.chunk_id,
                    chunk.paper_id,
                    chunk.title,
                    chunk.text,
                    chunk.section,
                    chunk.year,
                    chunk.subsection,
                    chunk.source_location,
                    chunk.chunk_type,
                    chunk.table_label,
                    Vector(list(embedding)),
                )
            )
        return rows

    def similarity_search(
        self,
        query_embedding: Sequence[float],
        k: int = 5,
        paper_id: str | None = None,
        section: str | None = None,
        year: int | None = None,
    ) -> list[SearchResult]:
        """Return nearest chunks, optionally filtered by paper metadata."""
        if k < 1:
            raise ValueError("k must be greater than zero")
        if len(query_embedding) != self.embedding_dimensions:
            raise ValueError(
                f"Query embedding must have {self.embedding_dimensions} dimensions"
            )

        conditions: list[str] = []
        vector = Vector(list(query_embedding))
        parameters: list[object] = [vector]
        for column, value in (
            ("paper_id", paper_id),
            ("section", section),
            ("year", year),
        ):
            if value is not None:
                conditions.append(f"{column} = %s")
                parameters.append(value)
        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        parameters.append(k)

        with self._connection() as connection, connection.cursor() as cursor:
            cursor.execute(
                f"""
                    SELECT
                        chunk_id, paper_id, title, text, section, year,
                        subsection, source_location, chunk_type, table_label,
                        1 - (embedding <=> %s) AS score
                    FROM paper_chunks
                    {where_clause}
                    ORDER BY embedding <=> %s
                    LIMIT %s
                    """,
                [parameters[0], *parameters[1:-1], parameters[0], parameters[-1]],
            )
            rows = cursor.fetchall()

        return [
            SearchResult(
                chunk=Chunk(
                    chunk_id=row[0],
                    paper_id=row[1],
                    title=row[2],
                    text=row[3],
                    section=row[4],
                    year=row[5],
                    subsection=row[6],
                    source_location=row[7],
                    chunk_type=row[8],
                    table_label=row[9],
                ),
                score=float(row[10]),
            )
            for row in rows
        ]

    def full_text_search(
        self,
        query: str,
        k: int = 5,
        paper_id: str | None = None,
        section: str | None = None,
        year: int | None = None,
    ) -> list[SearchResult]:
        """Return chunks ranked by PostgreSQL full-text relevance."""
        if not query.strip():
            raise ValueError("Full-text query must not be empty")
        if k < 1:
            raise ValueError("k must be greater than zero")

        conditions = ["search_vector @@ websearch_to_tsquery('english', %s)"]
        parameters: list[object] = [query]
        for column, value in (
            ("paper_id", paper_id),
            ("section", section),
            ("year", year),
        ):
            if value is not None:
                conditions.append(f"{column} = %s")
                parameters.append(value)
        parameters.append(k)

        with self._connection() as connection, connection.cursor() as cursor:
            cursor.execute(
                f"""
                    SELECT
                        chunk_id, paper_id, title, text, section, year,
                        subsection, source_location, chunk_type, table_label,
                        ts_rank_cd(
                            search_vector,
                            websearch_to_tsquery('english', %s)
                        ) AS score
                    FROM paper_chunks
                    WHERE {" AND ".join(conditions)}
                    ORDER BY score DESC
                    LIMIT %s
                    """,
                [query, *parameters],
            )
            rows = cursor.fetchall()

        return [
            SearchResult(
                chunk=Chunk(
                    chunk_id=row[0],
                    paper_id=row[1],
                    title=row[2],
                    text=row[3],
                    section=row[4],
                    year=row[5],
                    subsection=row[6],
                    source_location=row[7],
                    chunk_type=row[8],
                    table_label=row[9],
                ),
                score=float(row[10]),
            )
            for row in rows
        ]

    def list_chunks(
        self,
        paper_id: str | None = None,
        year: int | None = None,
        chunk_type: str | None = None,
    ) -> list[Chunk]:
        """List indexed chunks without loading their embeddings."""
        conditions: list[str] = []
        parameters: list[object] = []
        for column, value in (
            ("paper_id", paper_id),
            ("year", year),
            ("chunk_type", chunk_type),
        ):
            if value is not None:
                conditions.append(f"{column} = %s")
                parameters.append(value)
        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""

        with self._connection() as connection, connection.cursor() as cursor:
            cursor.execute(
                f"""
                    SELECT
                        chunk_id, paper_id, title, text, section, year,
                        subsection, source_location, chunk_type, table_label
                    FROM paper_chunks
                    {where_clause}
                    ORDER BY paper_id, chunk_id
                    """,
                parameters,
            )
            rows = cursor.fetchall()

        return [
            Chunk(
                chunk_id=row[0],
                paper_id=row[1],
                title=row[2],
                text=row[3],
                section=row[4],
                year=row[5],
                subsection=row[6],
                source_location=row[7],
                chunk_type=row[8],
                table_label=row[9],
            )
            for row in rows
        ]
