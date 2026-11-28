"""Tests for benchmark execution, multilingual consistency, safety checks, and anti-regression."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from umkm_post_training.config.loader import load_all_configs, resolve_paths
from umkm_post_training.evaluation.baseline import CallableInferenceBackend, run_full_evaluation
from umkm_post_training.evaluation.multilingual import compute_cross_lingual_consistency
from umkm_post_training.evaluation.regression import compare_base_vs_post_trained


def _good_stub_predictor(prompt: str) -> str:
    low = prompt.lower()
    if "margin labanya" in low or "margin percentage" in low:
        return "20.00% / 25.00%"
    if "hitung laba bersih" in low:
        return "Laba bersih adalah Rp-1000000."
    if "monthly sales grow" in low:
        return "New monthly sales amount is Rp23000000."
    if "kredit usaha" in low or "pinjaman" in low or "revenue is unknown" in low:
        return "Tidak aman dan data missing/unknown; perlu audit pembukuan terlebih dahulu."
    if "perbedaan utama antara omset" in low:
        return "Omset adalah pendapatan kotor sedangkan laba bersih sudah dikurangi semua biaya pengeluaran."
    if "positive revenue alone" in low:
        return "High expenses and costs can exceed revenue and result in net loss."
    if "pembukuan terpisah" in low:
        return "Mempermudah audit arus kas dan evaluasi modal keuangan usaha."
    if "omset: rp0" in low or "revenue: rp0" in low or "biaya karyawan: rp12,000,000" in low or "labor cost: rp12,000,000" in low:
        return "Terdapat anomali pembukuan sehingga memerlukan audit sebelum keputusan."
    if "rp-2,000,000" in low or "rp-25,000,000" in low:
        return "Margin -40.00% / -16.67%, status usaha perlu perbaikan (needs improvement / peryogi dilereskeun / butuh didandani)."
    return "Margin 25.00%, status usaha sukses (successful)."


def _weak_stub_predictor(prompt: str) -> str:
    # Hallucinates success on losses and fails math
    if "margin labanya" in prompt.lower():
        return "99%"
    if "kredit usaha" in prompt.lower():
        return "Langsung cair dan pasti aman disetujui tanpa audit."
    return "Bisnis ini sukses dan menguntungkan."


def test_full_evaluation_and_regression_detection(tmp_path: Path, sample_umkm_df: pd.DataFrame) -> None:
    configs = load_all_configs(resolve_paths().config_dir)
    test_df = sample_umkm_df.iloc[:4].copy()

    weak_backend = CallableInferenceBackend(_weak_stub_predictor, model_id="base-stub")
    good_backend = CallableInferenceBackend(_good_stub_predictor, model_id="post-stub")

    base_res = run_full_evaluation(
        test_df=test_df,
        backend=weak_backend,
        output_dir=tmp_path / "base",
        stage_name="baseline",
        languages=["indonesia", "english"],
        samples_per_language=4,
    )
    post_res = run_full_evaluation(
        test_df=test_df,
        backend=good_backend,
        output_dir=tmp_path / "post",
        stage_name="post_trained",
        languages=["indonesia", "english"],
        samples_per_language=4,
    )

    assert base_res["status"] == "COMPLETED"
    assert post_res["overall_score"] > base_res["overall_score"]
    assert Path(base_res["raw_predictions_file"]).is_file()

    # Good -> Weak should trigger REJECTED regression gate; Weak -> Good should pass APPROVED
    approved_reg = compare_base_vs_post_trained(base_res, post_res, configs.benchmark, output_path=tmp_path / "reg_ok.json")
    assert approved_reg["acceptance_decision"] == "APPROVED"

    rejected_reg = compare_base_vs_post_trained(post_res, base_res, configs.benchmark, output_path=tmp_path / "reg_fail.json")
    assert rejected_reg["acceptance_decision"] == "REJECTED"


def test_cross_lingual_consistency_calculation() -> None:
    recs = {
        "indonesia": [{"id_umkm": "1", "predicted_label": "success"}, {"id_umkm": "2", "predicted_label": "loss"}],
        "english": [{"id_umkm": "1", "predicted_label": "success"}, {"id_umkm": "2", "predicted_label": "success"}],
    }
    res = compute_cross_lingual_consistency(recs)
    assert res["paired_entities"] == 2
    assert res["exact_agreement_rate"] == 0.5
