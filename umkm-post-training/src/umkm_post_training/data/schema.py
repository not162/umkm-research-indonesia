"""Dataset schema enforcement, placeholder normalization, and numeric coercion."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np
import pandas as pd

UMKM_PRIMARY_COLUMNS: list[str] = [
    "id_umkm",
    "nama_usaha",
    "jenis_usaha",
    "tenaga_kerja_perempuan",
    "tenaga_kerja_laki_laki",
    "aset",
    "omset",
    "marketplace",
    "kapasitas_produksi",
    "status_legalitas",
    "tahun_berdiri",
    "laba",
    "biaya_karyawan",
    "jumlah_pelanggan",
]

UMKM_NUMERIC_COLUMNS: list[str] = [
    "tenaga_kerja_perempuan",
    "tenaga_kerja_laki_laki",
    "aset",
    "omset",
    "kapasitas_produksi",
    "tahun_berdiri",
    "laba",
    "biaya_karyawan",
    "jumlah_pelanggan",
]

PLACEHOLDER_TOKENS = {"", "unknown", "nan", "none", "null", "na", "n/a"}


@dataclass(frozen=True)
class SchemaValidationResult:
    passed: bool
    row_count: int
    column_count: int
    missing_columns: list[str]
    extra_columns: list[str]
    dtypes: dict[str, str]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def normalize_placeholders(
    df: pd.DataFrame,
    columns: Iterable[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Replace literal placeholder strings ('unknown', 'nan', '') with pd.NA without altering original df."""
    clean = df.copy()
    target_cols = list(columns) if columns is not None else list(clean.columns)
    replaced_counts: dict[str, int] = {}

    for col in target_cols:
        if col not in clean.columns:
            continue
        series = clean[col]
        if pd.api.types.is_string_dtype(series) or series.dtype == object:
            stripped = series.astype("string").str.strip()
            mask = stripped.str.lower().isin(PLACEHOLDER_TOKENS).fillna(False)
            count = int(mask.sum())
            if count > 0:
                clean[col] = stripped.mask(mask, pd.NA)
            else:
                clean[col] = stripped
            replaced_counts[col] = count
        else:
            replaced_counts[col] = 0
    return clean, replaced_counts


def coerce_umkm_numeric(
    df: pd.DataFrame,
    numeric_columns: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Safely convert numeric UMKM columns to numeric dtype while preserving NaNs (no imputation)."""
    out = df.copy()
    cols = list(numeric_columns) if numeric_columns is not None else UMKM_NUMERIC_COLUMNS
    for col in cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def validate_schema(
    df: pd.DataFrame,
    expected_columns: Iterable[str] | None = None,
) -> SchemaValidationResult:
    """Verify required columns exist and report actual dtypes and shape."""
    expected = list(expected_columns) if expected_columns is not None else UMKM_PRIMARY_COLUMNS
    actual = list(df.columns)
    missing = [c for c in expected if c not in actual]
    extra = [c for c in actual if c not in expected]
    return SchemaValidationResult(
        passed=(len(missing) == 0 and len(df) > 0),
        row_count=int(len(df)),
        column_count=int(len(actual)),
        missing_columns=missing,
        extra_columns=extra,
        dtypes={col: str(dtype) for col, dtype in df.dtypes.items()},
    )


def normalize_business_name(name: object) -> str:
    """Normalize UMKM business name and prevent duplicated 'UD. UD.' prefixes."""
    if name is None or (isinstance(name, float) and np.isnan(name)) or pd.isna(name):
        return "UMKM Tidak Diketahui"
    text = str(name).strip()
    text = re.sub(r"^(?:UD\.?\s*){2,}", "UD. ", text, flags=re.IGNORECASE)
    return text or "UMKM Tidak Diketahui"
