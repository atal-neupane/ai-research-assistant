"""Application configuration."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Settings:
    """Settings shared by ingestion and retrieval components."""

    data_dir: str = "data"
    manifest_path: str = "manifest.csv"
    embedding_model: str = "BAAI/bge-m3"
