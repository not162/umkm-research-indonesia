"""Data discovery, loading, schema validation, quality checks, provenance, and manifests."""

from umkm_post_training.data.discovery import DiscoveredFile, discover_research_files
from umkm_post_training.data.loaders import (
    load_google_sheet,
    load_supporting_datasets,
    load_tabular_or_text,
    load_umkm_primary,
)
from umkm_post_training.data.manifest import build_dataset_manifest, save_manifest
from umkm_post_training.data.provenance import (
    ProvenanceTier,
    build_provenance_record,
    compute_sha256,
    verify_immutability,
)
from umkm_post_training.data.quality import (
    analyze_missingness,
    detect_accounting_anomalies,
    detect_duplicates,
    run_quality_audit,
)
from umkm_post_training.data.schema import (
    UMKM_NUMERIC_COLUMNS,
    UMKM_PRIMARY_COLUMNS,
    SchemaValidationResult,
    coerce_umkm_numeric,
    normalize_business_name,
    normalize_placeholders,
    validate_schema,
)

__all__ = [
    "DiscoveredFile",
    "ProvenanceTier",
    "SchemaValidationResult",
    "UMKM_NUMERIC_COLUMNS",
    "UMKM_PRIMARY_COLUMNS",
    "analyze_missingness",
    "build_dataset_manifest",
    "build_provenance_record",
    "coerce_umkm_numeric",
    "compute_sha256",
    "detect_accounting_anomalies",
    "detect_duplicates",
    "discover_research_files",
    "load_google_sheet",
    "load_supporting_datasets",
    "load_tabular_or_text",
    "load_umkm_primary",
    "normalize_business_name",
    "normalize_placeholders",
    "run_quality_audit",
    "save_manifest",
    "validate_schema",
    "verify_immutability",
]
