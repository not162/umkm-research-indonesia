# Dataset Card: UMKM Post-Training & Alignment Dataset (v2.0)

- **Generated At (UTC)**: 2026-11-28T01:53:53.608749+00:00
- **Languages**: Indonesian (`id`), English (`en`), Sundanese (`su`), Javanese (`jv`)
- **Source Policy**: Original raw datasets remain immutable and read-only.

## Phase 1 — Verified Source Datasets
| Source ID | Format | Actual Rows | Columns |
| :--- | :--- | :--- | :--- |
| `primary_umkm` | csv | 13564 | 14 |
| `pondok_gede_sales` | xlsx | 7233 | 11 |
| `promosi_sales` | xlsx | 2029 | 28 |
| `success_survey` | xlsx | 250 | 13 |

## Phase 2 — Data Quality & Anomaly Audit (No Naive Imputation)
- **Rows Audited**: 13564
- **Placeholders Normalized (`unknown`/empty -> NaN)**: {'id_umkm': 29, 'nama_usaha': 0, 'jenis_usaha': 34, 'tenaga_kerja_perempuan': 0, 'tenaga_kerja_laki_laki': 0, 'aset': 0, 'omset': 0, 'marketplace': 36, 'kapasitas_produksi': 42, 'status_legalitas': 36, 'tahun_berdiri': 33, 'laba': 45, 'biaya_karyawan': 39, 'jumlah_pelanggan': 41}
- **Missing Entity IDs (`id_umkm`)**: 126
- **Duplicate Non-Null Entity IDs**: 0
- **Negative `laba` Rows**: 1192
- **Zero/Negative `omset` with Positive `laba`**: 129
- **`biaya_karyawan > omset` with Positive `laba`**: 12025

## Phase 4 — Entity-Aware Leakage-Free Splits
- **Seed**: `42` | **Entity Key**: `id_umkm`
- **Train**: 10750 rows (10750 entities)
- **Validation**: 1343 rows (1343 entities)
- **Test**: 1345 rows (1345 entities)
- **Overlap Checks**: `{'train_test_overlap': 0, 'train_val_overlap': 0, 'val_test_overlap': 0}`

## Multilingual SFT Subsets
| Language | Samples | Human Validated | Category Breakdown |
| :--- | :--- | :--- | :--- |
| `indonesia` | 500 | False | `{'anomaly': 445, 'loss': 44, 'success': 11}` |
| `english` | 500 | False | `{'anomaly': 445, 'loss': 44, 'success': 11}` |
| `sunda` | 500 | False | `{'anomaly': 445, 'loss': 44, 'success': 11}` |
| `jawa` | 500 | False | `{'anomaly': 445, 'loss': 44, 'success': 11}` |

## Phase 5 — DPO Preference Pairs (Provenance Separated)
- **Total Validated Pairs**: 301
- **Human-Validated Pairs**: 1
- **Programmatic / Synthetic Pairs**: 300

## Phase 6 — Recursive Corrective Datasets
- **Latest Version**: `v1`
- **Recorded Versions**: 1

