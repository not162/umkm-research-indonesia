"""Error classification and root-cause taxonomy analysis (Phase 6 Sprint 6.2 & 6.3)."""

from __future__ import annotations

from collections import Counter
from typing import Any

from umkm_post_training.recursive.failure_detection import (
    TRAP_HIGH_REVENUE_EXTREME_LOSS,
    TRAP_LABOR_COST_EXCEEDS_REVENUE,
    TRAP_NEGATIVE_LABA,
    TRAP_PROFIT_EXCEEDS_REVENUE,
    TRAP_ZERO_REVENUE_POSITIVE_PROFIT,
)

ROOT_CAUSE_MAP: dict[str, str] = {
    TRAP_HIGH_REVENUE_EXTREME_LOSS: "Revenue magnitude bias masking severe net operational losses.",
    TRAP_NEGATIVE_LABA: "Binary or heuristic misclassification treating active revenue as business success despite net loss.",
    TRAP_ZERO_REVENUE_POSITIVE_PROFIT: "Upstream zero-imputation on missing omset or missing non-operating revenue disclosure.",
    TRAP_PROFIT_EXCEEDS_REVENUE: "Accounting identity violation where net profit exceeds gross revenue.",
    TRAP_LABOR_COST_EXCEEDS_REVENUE: "Synthetic tabular scaling discrepancy or missing cost-allocation context.",
}


def analyze_error_taxonomy(
    findings: list[dict[str, Any]],
    total_scanned: int,
) -> dict[str, Any]:
    """Summarize trap counts, multi-label occurrences, sector breakdown, and root causes."""
    primary_counts = Counter(item["primary_category"] for item in findings)
    all_trap_counts = Counter(trap for item in findings for trap in item.get("all_traps", []))
    sector_counts = Counter(item.get("jenis_usaha", "Umum") for item in findings)

    taxonomy_breakdown = {
        cat: {
            "primary_count": primary_counts.get(cat, 0),
            "total_occurrences": all_trap_counts.get(cat, 0),
            "root_cause": ROOT_CAUSE_MAP.get(cat, "Unclassified domain/model failure."),
        }
        for cat in sorted(set(primary_counts) | set(all_trap_counts))
    }

    return {
        "total_records_scanned": int(total_scanned),
        "total_flagged_records": len(findings),
        "flagged_rate": round(len(findings) / max(total_scanned, 1), 4),
        "taxonomy": taxonomy_breakdown,
        "top_sectors": dict(sector_counts.most_common(10)),
    }
