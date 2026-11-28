"""Read-only dataset loaders supporting Mode A (Colab/gspread) and Mode B (Antigravity local)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

OPTIMIZED_UMKM_DTYPES: dict[str, Any] = {
    "id_umkm": "string",
    "nama_usaha": "string",
    "jenis_usaha": "string",
    "tenaga_kerja_perempuan": "string",
    "tenaga_kerja_laki_laki": "string",
    "aset": "string",
    "omset": "string",
    "marketplace": "string",
    "kapasitas_produksi": "string",
    "status_legalitas": "string",
    "tahun_berdiri": "string",
    "laba": "string",
    "biaya_karyawan": "string",
    "jumlah_pelanggan": "string",
}


def load_tabular_or_text(path: Path, sheet_name: str | int = 0) -> pd.DataFrame | dict[str, Any] | list[Any] | str:
    """Load CSV, XLSX/XLS, JSONL, JSON, or TXT read-only based on file suffix."""
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    ext = path.suffix.lower()
    if ext == ".csv":
        return pd.read_csv(path, low_memory=False)
    if ext in {".xlsx", ".xls"}:
        return pd.read_excel(path, sheet_name=sheet_name)
    if ext == ".jsonl":
        records: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    records.append(json.loads(stripped))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSONL in {path} line {line_num}: {exc}") from exc
        return pd.DataFrame(records)
    if ext == ".json":
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    if ext == ".txt":
        return path.read_text(encoding="utf-8")
    raise ValueError(f"Unsupported file format '{ext}' for {path}")


def load_google_sheet(spreadsheet_name: str, worksheet_index: int = 0) -> pd.DataFrame:
    """Load a Google Sheet via gspread in Colab when authenticated."""
    try:
        import gspread
        from google.auth import default
    except ImportError as exc:
        raise RuntimeError(
            "gspread and google-auth are required for Google Sheets loading in Colab Mode."
        ) from exc

    creds, _ = default()
    client = gspread.authorize(creds)
    sheet = client.open(spreadsheet_name).get_worksheet(worksheet_index)
    return pd.DataFrame(sheet.get_all_records())


def load_umkm_primary(
    data_root: Path,
    prefer_raw_xlsx: bool = False,
    allow_gspread_fallback: bool = False,
) -> tuple[pd.DataFrame, Path | str]:
    """Load the primary UMKM dataset without mutating source files.

    When prefer_raw_xlsx=True, loads dataset_umkm.xlsx (preserving raw NaNs before CSV 0.0 imputation).
    Otherwise prefers hasil_result/cleaned_umkm_dataset.csv with safe string preservation so
    downstream schema normalization can detect 'unknown' placeholders cleanly.
    """
    cleaned_csv = data_root / "hasil_result" / "cleaned_umkm_dataset.csv"
    raw_xlsx = data_root / "dataset_umkm.xlsx"

    if prefer_raw_xlsx and raw_xlsx.is_file():
        df = pd.read_excel(raw_xlsx, dtype=str)
        return df, raw_xlsx

    if cleaned_csv.is_file():
        df = pd.read_csv(cleaned_csv, dtype=OPTIMIZED_UMKM_DTYPES, keep_default_na=True, low_memory=False)
        return df, cleaned_csv

    if raw_xlsx.is_file():
        df = pd.read_excel(raw_xlsx, dtype=str)
        return df, raw_xlsx

    if allow_gspread_fallback:
        logger.info("Local UMKM files missing; attempting gspread fallback for 'dataset_umkm'.")
        df = load_google_sheet("dataset_umkm")
        return df, "gspread://dataset_umkm"

    raise FileNotFoundError(
        f"No primary UMKM dataset found under {data_root} "
        "(expected hasil_result/cleaned_umkm_dataset.csv or dataset_umkm.xlsx)."
    )


def load_supporting_datasets(data_root: Path, include_large_synthetic: bool = False) -> dict[str, pd.DataFrame]:
    """Load available supporting UMKM Excel datasets from data_root."""
    candidates = {
        "pondok_gede_sales": data_root / "dataset_penjualan_umkm_pondok_gede_2024_2025.xlsx",
        "promosi_sales": data_root / "dataset_penjualan_promosi_umkm.xlsx",
        "success_survey": data_root / "umkm_success_prediction_with_success.xlsx",
    }
    if include_large_synthetic:
        candidates["synthetic_umkm_data"] = data_root / "synthetic_umkm_data.xlsx"

    loaded: dict[str, pd.DataFrame] = {}
    for name, path in candidates.items():
        if path.is_file():
            df = load_tabular_or_text(path)
            if isinstance(df, pd.DataFrame):
                loaded[name] = df
    return loaded
