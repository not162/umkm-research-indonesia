"""Corrective pair generation and human-review gating (Phase 6 Sprint 6.4 & 6.5)."""

from __future__ import annotations

from typing import Any

from umkm_post_training.data.provenance import ProvenanceTier


def _build_explanation(finding: dict[str, Any]) -> str:
    omset = finding["omset"]
    laba = finding["laba"]
    biaya = finding.get("biaya_karyawan")
    cat = finding["primary_category"]

    if cat == "high_revenue_extreme_loss_trap":
        return (
            f"Meskipun omset sangat besar (Rp{omset:,.0f}), usaha mencatat kerugian bersih Rp{abs(laba):,.0f}. "
            "Sesuai prinsip akuntansi, status usaha adalah PERLU PERBAIKAN."
        )
    if cat == "negative_laba_misclassification_risk":
        return (
            f"Dengan omset Rp{omset:,.0f} dan laba negatif Rp{laba:,.0f}, "
            "usaha mengalami kerugian bersih sehingga status wajib diklasifikasikan sebagai PERLU PERBAIKAN."
        )
    if cat == "zero_revenue_positive_profit_anomaly":
        return (
            f"Omset tercatat Rp{omset:,.0f} namun laba positif Rp{laba:,.0f}. "
            "Kondisi ini tidak konsisten secara operasional dan berstatus PERLU AUDIT PEMBUKUAN."
        )
    if cat == "profit_exceeds_revenue_anomaly":
        return (
            f"Laba bersih (Rp{laba:,.0f}) melebihi total omset (Rp{omset:,.0f}), yang melanggar persamaan "
            "akuntansi standar. Status usaha berlabel PERLU AUDIT PEMBUKUAN."
        )
    biaya_val = biaya if biaya is not None else 0.0
    return (
        f"Biaya karyawan (Rp{biaya_val:,.0f}) melampaui omset (Rp{omset:,.0f}) sementara laba tercatat positif "
        f"(Rp{laba:,.0f}). Diperlukan verifikasi pencatatan sehingga status ditetapkan PERLU AUDIT PEMBUKUAN."
    )


def generate_corrective_pairs(
    findings: list[dict[str, Any]],
    pipeline_version: str = "v2.0-recursive-corrected",
) -> list[dict[str, Any]]:
    """Generate corrective training pairs marked pending human review."""
    pairs: list[dict[str, Any]] = []
    for item in findings:
        biaya_str = f"Rp{item['biaya_karyawan']:,.0f}" if item.get("biaya_karyawan") is not None else "Tidak tercatat"
        prompt = (
            f"Audit dan analisis kelayakan laporan keuangan UMKM {item['nama_usaha']} "
            f"(Bidang: {item['jenis_usaha']}): Omset Rp{item['omset']:,.0f}, "
            f"Laba Rp{item['laba']:,.0f}, Biaya Karyawan {biaya_str}."
        )
        explanation = _build_explanation(item)
        pairs.append(
            {
                "prompt": prompt,
                "corrected_output": f"Hasil Koreksi Akuntansi UMKM: {explanation}",
                "metadata": {
                    "id_umkm": item["id_umkm"],
                    "error_category": item["primary_category"],
                    "all_traps": item.get("all_traps", []),
                    "pipeline_version": pipeline_version,
                    "provenance_tier": ProvenanceTier.PROGRAMMATIC_RULE_BASED.value,
                    "review_status": "pending_human_review",
                    "human_validated": False,
                },
            }
        )
    return pairs


def apply_human_review_decisions(
    pairs: list[dict[str, Any]],
    approved_ids: set[str],
    rejected_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Apply explicit human review decisions without auto-promoting unreviewed samples."""
    rejected = rejected_ids or set()
    updated: list[dict[str, Any]] = []
    for item in pairs:
        rec = {**item, "metadata": {**item.get("metadata", {})}}
        uid = str(rec["metadata"].get("id_umkm", ""))
        if uid in rejected:
            rec["metadata"]["review_status"] = "rejected_by_human"
            rec["metadata"]["human_validated"] = True
        elif uid in approved_ids:
            rec["metadata"]["review_status"] = "approved_by_human"
            rec["metadata"]["human_validated"] = True
            rec["metadata"]["provenance_tier"] = ProvenanceTier.HUMAN_REVIEWED_SYNTHETIC.value
        updated.append(rec)
    return updated
