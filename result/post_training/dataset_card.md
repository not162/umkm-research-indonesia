# Dataset Card: UMKM Post-Training & Alignment Dataset

## Dataset Summary
A high-quality instruction dataset designed to improve the financial logic, mathematical reasoning, and multilingual capabilities of LLMs in the context of Indonesian Micro, Small, and Medium Enterprises (UMKM/MSMEs).

## Dataset Structure
- **Total Records**: 13,564 raw rows (Leakage-free split: 10,779 Train / 2,688 Test)
- **Languages**: Indonesian, English, Sundanese, Javanese
- **Formats Available**:
  - Supervised Fine-Tuning (SFT) JSONL datasets per language.
  - Direct Preference Optimization (DPO) preference pairs (prompt, chosen, rejected).
  - Recursively corrected versioned JSONL addressing accounting & logic traps.

## Features Schema
- `id_umkm`: Unique identifier
- `nama_usaha`: Business Name
- `jenis_usaha`: Sector/Industry
- `aset`: Total Assets
- `omset`: Revenue
- `laba`: Net Profit
- `biaya_karyawan`: Employee Salaries / Operational Cost
- `jumlah_pelanggan`: Customer Count

## Provenance & Curation
- **Primary Sources**: Synthesized and aligned based on regional Indonesian UMKM business behaviors, validated recursively to fix logical traps (such as negative profit misclassifications and accounting violations).
