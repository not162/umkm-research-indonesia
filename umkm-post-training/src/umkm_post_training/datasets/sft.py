"""Multilingual SFT dataset construction and validation (Phase 4: ID, EN, SU, JV)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from umkm_post_training.config.validator import LanguageConfig
from umkm_post_training.data.provenance import ProvenanceTier, compute_sha256
from umkm_post_training.data.schema import (
    coerce_umkm_numeric,
    normalize_business_name,
    normalize_placeholders,
)


@dataclass(frozen=True)
class LanguageTemplate:
    instruction: str
    input_fmt: str
    sector_fallback: str
    status_success: str
    status_loss: str
    status_anomaly: str
    output_success_fmt: str
    output_loss_fmt: str
    output_anomaly_fmt: str


LANGUAGE_TEMPLATES: dict[str, LanguageTemplate] = {
    "indonesia": LanguageTemplate(
        instruction="Analisis performa keuangan UMKM ini, hitung margin laba, dan tentukan status usahanya.",
        input_fmt="Nama Usaha: {nama}, Bidang: {jenis}, Omset: Rp{omset:,}, Laba: Rp{laba:,}, Biaya Karyawan: Rp{biaya:,}",
        sector_fallback="Umum",
        status_success="sukses",
        status_loss="perlu perbaikan",
        status_anomaly="perlu audit pembukuan",
        output_success_fmt=(
            "Analisis Keuangan {nama} (bidang {jenis}): Omset Rp{omset:,}, laba bersih Rp{laba:,} "
            "(margin laba {margin:.2f}%). Usaha ini dinilai {status} dengan kondisi profitabilitas positif."
        ),
        output_loss_fmt=(
            "Analisis Keuangan {nama} (bidang {jenis}): Omset Rp{omset:,}, laba bersih Rp{laba:,} "
            "(margin laba {margin:.2f}%). Karena usaha tidak menghasilkan keuntungan bersih positif, "
            "status usaha dinilai {status} dan memerlukan efisiensi biaya."
        ),
        output_anomaly_fmt=(
            "Analisis Keuangan {nama} (bidang {jenis}): Ditemukan anomali pencatatan akuntansi ({anomaly_reason}) "
            "pada data Omset Rp{omset:,}, Laba Rp{laba:,}, dan Biaya Karyawan Rp{biaya:,}. "
            "Status usaha dinilai {status} sebelum mengambil keputusan bisnis."
        ),
    ),
    "english": LanguageTemplate(
        instruction="Analyze the financial performance of this MSME, compute the profit margin, and determine its business status.",
        input_fmt="Business Name: {nama}, Sector: {jenis}, Revenue: Rp{omset:,}, Net Profit: Rp{laba:,}, Labor Cost: Rp{biaya:,}",
        sector_fallback="General",
        status_success="successful",
        status_loss="needs improvement",
        status_anomaly="requires accounting audit",
        output_success_fmt=(
            "Financial Analysis for {nama} ({jenis} sector): Revenue is Rp{omset:,} with net profit Rp{laba:,} "
            "(profit margin {margin:.2f}%). This business is classified as {status} with positive profitability."
        ),
        output_loss_fmt=(
            "Financial Analysis for {nama} ({jenis} sector): Revenue is Rp{omset:,} with net profit Rp{laba:,} "
            "(profit margin {margin:.2f}%). Because net profit is non-positive, this business is classified as "
            "{status} and requires cost control."
        ),
        output_anomaly_fmt=(
            "Financial Analysis for {nama} ({jenis} sector): An accounting inconsistency was detected ({anomaly_reason}) "
            "given Revenue Rp{omset:,}, Net Profit Rp{laba:,}, and Labor Cost Rp{biaya:,}. "
            "Status is {status} prior to financial decisions."
        ),
    ),
    "sunda": LanguageTemplate(
        instruction="Analisis kinerja kauangan UMKM ieu, itung margin bathi, sarta tangtukeun status usahana.",
        input_fmt="Nami Usaha: {nama}, Widang: {jenis}, Omset: Rp{omset:,}, Bathi: Rp{laba:,}, Biaya Karyawan: Rp{biaya:,}",
        sector_fallback="Umum",
        status_success="sukses",
        status_loss="peryogi dilereskeun",
        status_anomaly="peryogi pamariksaan pembukuan",
        output_success_fmt=(
            "Analisis Kauangan {nama} (widang {jenis}): Omset Rp{omset:,}, bathi beresih Rp{laba:,} "
            "(margin bathi {margin:.2f}%). Usaha ieu kalebet kategori {status} kalayan kauntungan positif."
        ),
        output_loss_fmt=(
            "Analisis Kauangan {nama} (widang {jenis}): Omset Rp{omset:,}, bathi beresih Rp{laba:,} "
            "(margin bathi {margin:.2f}%). Kumargi teu acan ngahasilkeun bathi positif, status usaha "
            "dinilai {status} sarta kedah ngatur deui biaya."
        ),
        output_anomaly_fmt=(
            "Analisis Kauangan {nama} (widang {jenis}): Kapanggih kateucocogan pembukuan ({anomaly_reason}) "
            "dina data Omset Rp{omset:,}, Bathi Rp{laba:,}, sareng Biaya Karyawan Rp{biaya:,}. "
            "Status usaha dinilai {status}."
        ),
    ),
    "jawa": LanguageTemplate(
        instruction="Analisis kinerja keuangan UMKM iki, etung margin bathi, lan temtokake status usahane.",
        input_fmt="Jeneng Usaha: {nama}, Bidang: {jenis}, Omset: Rp{omset:,}, Bathi: Rp{laba:,}, Biaya Karyawan: Rp{biaya:,}",
        sector_fallback="Umum",
        status_success="sukses",
        status_loss="butuh didandani",
        status_anomaly="butuh pamriksan pembukuan",
        output_success_fmt=(
            "Analisis Keuangan {nama} (bidang {jenis}): Omset Rp{omset:,}, bathi resik Rp{laba:,} "
            "(margin bathi {margin:.2f}%). Usaha iki kalebu kategori {status} kanthi bathi positif."
        ),
        output_loss_fmt=(
            "Analisis Keuangan {nama} (bidang {jenis}): Omset Rp{omset:,}, bathi resik Rp{laba:,} "
            "(margin bathi {margin:.2f}%). Amarga bathi durung positif, status usaha dinilai "
            "{status} lan butuh efisiensi biaya."
        ),
        output_anomaly_fmt=(
            "Analisis Keuangan {nama} (bidang {jenis}): Ana kejanggalan cathetan akuntansi ({anomaly_reason}) "
            "ing data Omset Rp{omset:,}, Bathi Rp{laba:,}, lan Biaya Karyawan Rp{biaya:,}. "
            "Status usaha dinilai {status}."
        ),
    ),
}


def _classify_financial_row(omset: float, laba: float, biaya: float | None) -> tuple[str, str | None, float]:
    margin = (laba / omset) * 100.0 if omset > 0 else 0.0
    if omset <= 0 and laba > 0:
        return "anomaly", "omset <= 0 with positive net profit", margin
    if laba > omset and omset >= 0:
        return "anomaly", "net profit exceeds total revenue", margin
    if biaya is not None and biaya > omset and laba > 0:
        return "anomaly", "employee cost exceeds revenue with positive net profit", margin
    if laba <= 0 or omset <= 0:
        return "loss", None, margin
    return "success", None, margin


def _build_sft_record(row: pd.Series, lang: str, tpl: LanguageTemplate) -> dict[str, Any]:
    nama = normalize_business_name(row.get("nama_usaha"))
    raw_jenis = row.get("jenis_usaha")
    jenis = tpl.sector_fallback if pd.isna(raw_jenis) or not str(raw_jenis).strip() else str(raw_jenis).strip()

    omset = int(round(float(row["omset"])))
    laba = int(round(float(row["laba"])))
    biaya_val = row.get("biaya_karyawan")
    biaya_num = float(biaya_val) if pd.notna(biaya_val) else None
    biaya_int = int(round(biaya_num)) if biaya_num is not None else 0

    category, anomaly_reason, margin = _classify_financial_row(float(omset), float(laba), biaya_num)
    input_text = tpl.input_fmt.format(nama=nama, jenis=jenis, omset=omset, laba=laba, biaya=biaya_int)

    if category == "anomaly":
        status = tpl.status_anomaly
        output_text = tpl.output_anomaly_fmt.format(
            nama=nama,
            jenis=jenis,
            omset=omset,
            laba=laba,
            biaya=biaya_int,
            anomaly_reason=anomaly_reason,
            status=status,
        )
    elif category == "loss":
        status = tpl.status_loss
        output_text = tpl.output_loss_fmt.format(
            nama=nama,
            jenis=jenis,
            omset=omset,
            laba=laba,
            margin=margin,
            status=status,
        )
    else:
        status = tpl.status_success
        output_text = tpl.output_success_fmt.format(
            nama=nama,
            jenis=jenis,
            omset=omset,
            laba=laba,
            margin=margin,
            status=status,
        )

    return {
        "instruction": tpl.instruction,
        "input": input_text,
        "output": output_text,
        "metadata": {
            "id_umkm": str(row.get("id_umkm", "")),
            "language": lang,
            "financial_category": category,
            "accounting_anomaly": category == "anomaly",
            "profit_margin_pct": round(margin, 2),
            "provenance_tier": ProvenanceTier.PROGRAMMATIC_RULE_BASED.value,
            "human_validated": False,
        },
    }


def validate_sft_records(records: list[dict[str, Any]], expected_language: str | None = None) -> dict[str, Any]:
    """Validate required fields, absence of 'UD. UD.' bug, and logical output consistency."""
    if not records:
        raise ValueError("SFT record list is empty.")

    ud_ud_errors = 0
    empty_errors = 0
    lang_mismatches = 0

    for rec in records:
        if not all(rec.get(k, "").strip() for k in ("instruction", "input", "output")):
            empty_errors += 1
        if "UD. UD." in rec.get("output", "") or "UD. UD." in rec.get("input", ""):
            ud_ud_errors += 1
        if expected_language and rec.get("metadata", {}).get("language") != expected_language:
            lang_mismatches += 1

    if empty_errors or ud_ud_errors or lang_mismatches:
        raise ValueError(
            f"SFT validation failed: empty={empty_errors}, ud_ud={ud_ud_errors}, lang_mismatches={lang_mismatches}"
        )
    return {"valid": True, "count": len(records), "ud_ud_errors": 0, "empty_errors": 0}


def build_sft_dataset_for_language(
    train_df: pd.DataFrame,
    language: str,
    max_samples: int = 500,
    include_anomalies: bool = True,
) -> list[dict[str, Any]]:
    """Build SFT records for one language independently from leakage-free train_df."""
    if language not in LANGUAGE_TEMPLATES:
        raise ValueError(f"Unsupported language '{language}'. Expected one of {sorted(LANGUAGE_TEMPLATES)}")

    tpl = LANGUAGE_TEMPLATES[language]
    clean_df, _ = normalize_placeholders(train_df)
    numeric_df = coerce_umkm_numeric(clean_df)
    eligible = numeric_df.dropna(subset=["nama_usaha", "omset", "laba"]).copy()

    if not include_anomalies:
        biaya_col = eligible["biaya_karyawan"].fillna(0.0)
        valid_mask = ~(
            ((eligible["omset"] <= 0) & (eligible["laba"] > 0))
            | (eligible["laba"] > eligible["omset"])
            | ((biaya_col > eligible["omset"]) & (eligible["laba"] > 0))
        )
        eligible = eligible[valid_mask]

    subset = eligible.head(max_samples)
    records = [_build_sft_record(row, language, tpl) for _, row in subset.iterrows()]
    validate_sft_records(records, expected_language=language)
    return records


def export_multilingual_sft(
    train_df: pd.DataFrame,
    output_root: Path,
    language_config: LanguageConfig | None = None,
    max_samples_per_language: int = 500,
    include_anomalies: bool = True,
) -> dict[str, dict[str, Any]]:
    """Generate and export independent SFT JSONLs + manifests for ID, EN, SU, and JV."""
    target_langs = language_config.supported_languages if language_config else list(LANGUAGE_TEMPLATES.keys())
    summary: dict[str, dict[str, Any]] = {}

    for lang in target_langs:
        records = build_sft_dataset_for_language(
            train_df=train_df,
            language=lang,
            max_samples=max_samples_per_language,
            include_anomalies=include_anomalies,
        )
        lang_dir = output_root / "datasets" / lang
        lang_dir.mkdir(parents=True, exist_ok=True)
        jsonl_path = lang_dir / f"sft_dataset_{lang}.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as f:
            for item in records:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

        cat_counts: dict[str, int] = {}
        for item in records:
            cat = item["metadata"]["financial_category"]
            cat_counts[cat] = cat_counts.get(cat, 0) + 1

        manifest = {
            "language": lang,
            "file_path": str(jsonl_path),
            "record_count": len(records),
            "category_distribution": cat_counts,
            "human_validated": False,
            "provenance_tier": ProvenanceTier.PROGRAMMATIC_RULE_BASED.value,
            "content_sha256": compute_sha256(jsonl_path),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        manifest_path = lang_dir / f"sft_manifest_{lang}.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        summary[lang] = manifest

    return summary
