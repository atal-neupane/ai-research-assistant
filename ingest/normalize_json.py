"""Normalize parsed LaTeX token JSON into papers ready for chunking."""

from ai_research_assistant.ingestion.json_normalizer import (
    main,
    normalize_json,
    normalize_json_files,
)

__all__ = ["main", "normalize_json", "normalize_json_files"]

if __name__ == "__main__":
    main()
