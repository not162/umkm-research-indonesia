"""Recursive data discovery across Colab Drive or local Antigravity data roots."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

SUPPORTED_DATA_EXTENSIONS = {".csv", ".xlsx", ".xls", ".jsonl", ".json", ".txt"}
DEFAULT_EXCLUDE_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "venv",
    ".cache",
    "backups",
    "umkm-post-training",
}


@dataclass(frozen=True)
class DiscoveredFile:
    source_id: str
    relative_path: str
    absolute_path: str
    extension: str
    size_bytes: int
    category: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _classify_file(rel_path: str, ext: str) -> str:
    low = rel_path.replace("\\", "/").lower()
    if ext == ".gsheet":
        return "gsheet_shortcut"
    if "cleaned_umkm_dataset" in low or low == "dataset_umkm.xlsx":
        return "primary_umkm"
    if ext in {".xlsx", ".xls"}:
        return "supporting_tabular"
    if low.startswith("refactored_pipeline/") or low.startswith("result/"):
        return "legacy_artifact"
    if ext in SUPPORTED_DATA_EXTENSIONS:
        return "research_data"
    return "other"


def discover_research_files(
    data_root: Path,
    exclude_dirs: Iterable[str] | None = None,
) -> list[DiscoveredFile]:
    """Recursively discover files under data_root without mutating source directories."""
    if not data_root.exists():
        raise FileNotFoundError(f"Configured data_root does not exist: {data_root}")

    excluded = set(DEFAULT_EXCLUDE_DIRS if exclude_dirs is None else exclude_dirs)
    discovered: list[DiscoveredFile] = []

    for path in sorted(data_root.rglob("*")):
        if any(part in excluded for part in path.relative_to(data_root).parts):
            continue
        if not path.is_file():
            continue
        rel = path.relative_to(data_root).as_posix()
        ext = path.suffix.lower()
        source_id = rel.replace("/", "__").replace(".", "_")
        discovered.append(
            DiscoveredFile(
                source_id=source_id,
                relative_path=rel,
                absolute_path=str(path.resolve()),
                extension=ext,
                size_bytes=path.stat().st_size,
                category=_classify_file(rel, ext),
            )
        )
    return discovered
