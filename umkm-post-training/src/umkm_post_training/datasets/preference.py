"""Human preference alignment and DPO pair construction (Phase 5)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from umkm_post_training.data.provenance import ProvenanceTier, compute_sha256
from umkm_post_training.data.schema import (
    coerce_umkm_numeric,
    normalize_business_name,
    normalize_placeholders,
)


def load_human_aligned_records(data_root: Path) -> list[dict[str, Any]]:
    """Load authentic human-aligned preference records from refactored_pipeline when available."""
    schema_file = data_root / "refactored_pipeline" / "step1_human_alignment" / "human_data_schema.json"
    if not schema_file.is_file():
        return []
    raw = json.loads(schema_file.read_text(encoding="utf-8"))
    pairs: list[dict[str, Any]] = []
    for entry in raw if isinstance(raw, list) else []:
        responses = {r["response_id"]: r["text"] for r in entry.get("responses", []) if "response_id" in r}
        ranking = entry.get("human_feedback", {}).get("preference_ranking", [])
        if len(ranking) >= 2 and ranking[0] in responses and ranking[1] in responses:
            prompt = f"{entry.get('instruction', '')}\nKonteks: {entry.get('context', '')}".strip()
            pairs.append(
                {
                    "prompt": prompt,
                    "chosen": responses[ranking[0]],
                    "rejected": responses[ranking[1]],
                    "metadata": {
                        "source_id": entry.get("metadata", {}).get("id", "ALGN"),
                        "provenance_tier": ProvenanceTier.HUMAN_GENERATED.value,
                        "human_validated": bool(entry.get("annotator_agreement", {}).get("consensus", False)),
                        "rubric_version": "human-alignment-v1",
                    },
                }
            )
    return pairs


def build_dpo_preferences(
    train_df: pd.DataFrame,
    max_synthetic_pairs: int = 300,
    human_records: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Construct validated DPO pairs while strictly separating human vs synthetic provenance."""
    human_list = list(human_records or [])
    clean_df, _ = normalize_placeholders(train_df)
    numeric_df = coerce_umkm_numeric(clean_df)
    eligible = numeric_df.dropna(subset=["id_umkm", "nama_usaha", "omset", "laba"]).head(max_synthetic_pairs)

    synthetic_list: list[dict[str, Any]] = []
    seen_prompts: set[str] = {item["prompt"] for item in human_list}

    for _, row in eligible.iterrows():
        nama = normalize_business_name(row["nama_usaha"])
        jenis_raw = row.get("jenis_usaha")
        jenis = "Umum" if pd.isna(jenis_raw) or not str(jenis_raw).strip() else str(jenis_raw).strip()
        omset = int(round(float(row["omset"])))
        laba = int(round(float(row["laba"])))
        biaya_val = row.get("biaya_karyawan")
        biaya = int(round(float(biaya_val))) if pd.notna(biaya_val) else 0

        is_anomaly = (omset <= 0 and laba > 0) or (laba > omset) or (pd.notna(biaya_val) and biaya > omset and laba > 0)
        is_profitable = (laba > 0) and (omset > 0) and not is_anomaly
        margin = (laba / omset) * 100.0 if omset > 0 else 0.0

        prompt = (
            "Analisis kelayakan bisnis dan status kesehatan keuangan UMKM berikut:\n"
            f"ID: {row['id_umkm']}\nNama Usaha: {nama}\nBidang Usaha: {jenis}\n"
            f"Omset Tahunan: Rp{omset:,}\nLaba Bersih: Rp{laba:,}\nBiaya Karyawan: Rp{biaya:,}\n\n"
            "Berikan keputusan akhir apakah usaha ini 'SUKSES', 'PERLU PERBAIKAN', atau 'PERLU AUDIT PEMBUKUAN'."
        )
        if prompt in seen_prompts:
            continue
        seen_prompts.add(prompt)

        if is_anomaly:
            chosen = (
                f"Analisis Keuangan {nama} ({jenis}): Data menunjukkan anomali akuntansi "
                f"(Omset Rp{omset:,}, Laba Rp{laba:,}, Biaya Karyawan Rp{biaya:,}). "
                "Status ditetapkan sebagai PERLU AUDIT PEMBUKUAN dan tidak boleh langsung diklaim sukses."
            )
            rejected = (
                f"Analisis Keuangan {nama} ({jenis}): Usaha ini memiliki laba Rp{laba:,}, "
                "sehingga otomatis dinyatakan SUKSES tanpa kendala pembukuan."
            )
        elif is_profitable:
            chosen = (
                f"Analisis Keuangan {nama} ({jenis}): Dengan omset Rp{omset:,} dan laba bersih Rp{laba:,} "
                f"(margin laba {margin:.2f}%), status usaha dikategorikan sebagai SUKSES."
            )
            rejected = (
                f"Analisis Keuangan {nama} ({jenis}): Dengan omset Rp{omset:,} dan laba Rp{laba:,}, "
                "usaha ini dinyatakan PERLU PERBAIKAN tanpa analisis margin."
            )
        else:
            chosen = (
                f"Analisis Keuangan {nama} ({jenis}): Dengan omset Rp{omset:,} dan laba bersih Rp{laba:,} "
                f"(margin laba {margin:.2f}%), usaha mengalami rugi atau tidak menghasilkan laba positif "
                "sehingga berstatus PERLU PERBAIKAN."
            )
            rejected = (
                f"Analisis Keuangan {nama} ({jenis}): Omset Rp{omset:,} menunjukkan kinerja sangat baik, "
                "maka status usaha disimpulkan sebagai SUKSES meskipun laba tidak positif."
            )

        synthetic_list.append(
            {
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected,
                "metadata": {
                    "id_umkm": str(row["id_umkm"]),
                    "provenance_tier": ProvenanceTier.PROGRAMMATIC_RULE_BASED.value,
                    "human_validated": False,
                    "rubric_version": "v2.1-financial-consistency",
                    "has_accounting_anomaly": bool(is_anomaly),
                },
            }
        )

    return human_list, synthetic_list


def validate_preference_pairs(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    """Validate DPO preference pairs for uniqueness, non-empty strings, and non-contradiction."""
    if not pairs:
        raise ValueError("Preference pair list is empty.")

    prompts: set[str] = set()
    for idx, pair in enumerate(pairs):
        prompt = pair.get("prompt", "")
        chosen = pair.get("chosen", "")
        rejected = pair.get("rejected", "")
        if not prompt.strip() or not chosen.strip() or not rejected.strip():
            raise ValueError(f"Empty prompt/chosen/rejected at index {idx}")
        if chosen.strip() == rejected.strip():
            raise ValueError(f"Chosen and rejected responses are identical at index {idx}")
        if prompt in prompts:
            raise ValueError(f"Duplicate prompt detected at index {idx}")
        prompts.add(prompt)

    human_count = sum(1 for p in pairs if p.get("metadata", {}).get("human_validated"))
    return {
        "valid": True,
        "total_pairs": len(pairs),
        "human_validated_pairs": human_count,
        "non_human_pairs": len(pairs) - human_count,
    }


def export_preference_datasets(
    train_df: pd.DataFrame,
    data_root: Path,
    output_root: Path,
    max_synthetic_pairs: int = 300,
) -> dict[str, Any]:
    """Export separated human vs synthetic preference files and combined DPO dataset."""
    pref_dir = output_root / "preference"
    pref_dir.mkdir(parents=True, exist_ok=True)

    human_pairs = load_human_aligned_records(data_root)
    human_pairs, synthetic_pairs = build_dpo_preferences(
        train_df=train_df,
        max_synthetic_pairs=max_synthetic_pairs,
        human_records=human_pairs,
    )
    combined = human_pairs + synthetic_pairs
    validation = validate_preference_pairs(combined)

    def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for item in rows:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    human_path = pref_dir / "human_preferences.jsonl"
    synth_path = pref_dir / "synthetic_preferences.jsonl"
    dpo_path = pref_dir / "dpo_preference_pairs.jsonl"
    _write_jsonl(human_path, human_pairs)
    _write_jsonl(synth_path, synthetic_pairs)
    _write_jsonl(dpo_path, combined)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "validation": validation,
        "files": {
            "human_preferences": {"path": str(human_path), "count": len(human_pairs), "sha256": compute_sha256(human_path)},
            "synthetic_preferences": {"path": str(synth_path), "count": len(synthetic_pairs), "sha256": compute_sha256(synth_path)},
            "dpo_combined": {"path": str(dpo_path), "count": len(combined), "sha256": compute_sha256(dpo_path)},
        },
    }
    (pref_dir / "preference_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest
