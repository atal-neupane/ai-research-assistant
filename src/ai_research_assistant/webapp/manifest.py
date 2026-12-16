"""Safe read and update operations for the project paper manifest."""

import csv
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from ai_research_assistant.config import Settings

MANIFEST_FIELDS = (
    "arxiv_id",
    "title",
    "date",
    "venue",
    "category",
    "code_url",
    "is_thesis_baseline",
    "status",
)
PROJECT_ROOT = Path(__file__).resolve().parents[3]


class ManifestRowNotFound(LookupError):
    """Raised when an edit or delete targets a missing manifest row."""


def manifest_path() -> Path:
    """Return the configured manifest path, resolved from the project root."""
    path = Path(Settings.from_env().manifest_path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_manifest() -> tuple[list[str], list[dict[str, str]]]:
    """Load the manifest and verify the columns required by the web form."""
    with manifest_path().open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise ValueError("The manifest is missing its header row.")
        missing_fields = set(MANIFEST_FIELDS) - set(reader.fieldnames)
        if missing_fields:
            raise ValueError(
                "The manifest is missing required columns: "
                + ", ".join(sorted(missing_fields))
            )
        return list(reader.fieldnames), [
            {key: value or "" for key, value in row.items() if key is not None}
            for row in reader
        ]


def add_manifest_row(values: dict[str, str]) -> None:
    """Append a paper row while retaining the existing manifest columns."""
    headers, rows = load_manifest()
    rows.append({header: values.get(header, "") for header in headers})
    _write_manifest(headers, rows)


def update_manifest_row(row_index: int, values: dict[str, str]) -> None:
    """Replace one manifest row, preserving any additional CSV columns."""
    headers, rows = load_manifest()
    if not 0 <= row_index < len(rows):
        raise ManifestRowNotFound(f"Manifest row {row_index} does not exist.")
    rows[row_index].update({key: values.get(key, "") for key in MANIFEST_FIELDS})
    _write_manifest(headers, rows)


def delete_manifest_row(row_index: int) -> None:
    """Remove one manifest row."""
    headers, rows = load_manifest()
    if not 0 <= row_index < len(rows):
        raise ManifestRowNotFound(f"Manifest row {row_index} does not exist.")
    del rows[row_index]
    _write_manifest(headers, rows)


def _write_manifest(headers: list[str], rows: list[dict[str, str]]) -> None:
    path = manifest_path()
    temporary_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w",
            newline="",
            encoding="utf-8",
            dir=path.parent,
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            writer = csv.DictWriter(temporary, fieldnames=headers)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary_path, path)
    except OSError:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise
