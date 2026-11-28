# Data Dictionary

## 1. Primary UMKM Dataset (`dataset_umkm.xlsx` / `hasil_result/cleaned_umkm_dataset.csv`)
13,564 rows, 14 columns. Raw sources remain immutable.

| Column | Normalized Type | Description | Known Audit Findings |
| :--- | :--- | :--- | :--- |
| `id_umkm` | `string` (entity key) | Unique UMKM business identifier | `97` NaN + `29` literal `"unknown"` strings in CSV (`unknown` normalized to `NaN` before splitting) |
| `nama_usaha` | `string` | Business name (all rows start with `UD. `) | Normalized via `normalize_business_name` to prevent `"UD. UD."` duplication |
| `jenis_usaha` | `string` | Industry sector (e.g., `Kesehatan`, `Perdagangan`, `Jasa`) | Contains `34` `"unknown"` strings in CSV; mapped to fallback sector during prompt rendering |
| `tenaga_kerja_perempuan` | `float` | Female employee count | `120` nulls in raw XLSX; `0` nulls in cleaned CSV |
| `tenaga_kerja_laki_laki` | `float` | Male employee count | `102` nulls in raw XLSX; `0` nulls in cleaned CSV |
| `aset` | `float` | Total assets (IDR) | `111` nulls in raw XLSX; `0` nulls in cleaned CSV |
| `omset` | `float` | Annual/period revenue (IDR) | `113` nulls in raw XLSX imputed to `0.0` in CSV; creates `omset<=0 & laba>0` anomalies |
| `marketplace` | `string` | Sales channel (`Tokopedia`, `Shopee`, `Bukalapak`, etc.) | Contains `"unknown"` placeholders |
| `kapasitas_produksi` | `float` | Production capacity | Contains blanks and `"unknown"` strings |
| `status_legalitas` | `string` | Registration status (`Terdaftar`, `Belum Terdaftar`) | Contains blanks and `"unknown"` strings |
| `tahun_berdiri` | `float/int` | Year established | Contains blanks and `"unknown"` strings |
| `laba` | `float` | Net profit (IDR; can be negative) | Contains blanks and `"unknown"` strings (`157` non-numeric in CSV) |
| `biaya_karyawan` | `float` | Employee salary cost (IDR) | Exceeds `omset` while `laba > 0` in `12,025` rows of cleaned CSV |
| `jumlah_pelanggan` | `float` | Customer count | Contains blanks and `"unknown"` strings |

## 2. Supporting Datasets (Read-Only under `UMKM_DATA_ROOT`)
- `synthetic_umkm_data.xlsx` (150,000 rows, 15 columns): `ID`, `Monthly_Revenue`, `Net_Profit_Margin (%)`, `Burn_Rate_Ratio`, `Transaction_Count`, `Avg_Historical_Rating`, `Review_Text`, `Review_Volatility`, `Business_Tenure_Months`, `Repeat_Order_Rate (%)`, `Digital_Adoption_Score`, `Peak_Hour_Latency`, `Location_Competitiveness`, `Sentiment_Score`, `Class`.
- `dataset_penjualan_umkm_pondok_gede_2024_2025.xlsx` (7,233 rows, 11 columns): Invoice-level retail transactions in Pondok Gede (`Invoice_ID`, `Tanggal`, `Nama_Produk`, `Kategori`, `Jumlah_Terjual`, `Harga_Satuan`, `Total_Penjualan`, `Metode_Pembayaran`, `Channel_Penjualan`, `Nama_Pelanggan`, `Wilayah`).
- `dataset_penjualan_promosi_umkm.xlsx` (2,029 rows, 28 columns): Transaction-level promo & discount data (`transaction_id`, `gross_sales`, `discount_amount`, `net_sales`, `order_status`, etc.).
- `umkm_success_prediction_with_success.xlsx` (250 rows, 13 columns): Owner profile tabular dataset with binary `Success` target.

## 3. Post-Training Generated Schemas
- **Multilingual SFT (`datasets/{lang}/sft_dataset_{lang}.jsonl`)**:
  `{"instruction": str, "input": str, "output": str, "metadata": {"id_umkm": str, "language": str, "financial_category": "success|loss|anomaly", "accounting_anomaly": bool, "profit_margin_pct": float, "provenance_tier": str, "human_validated": bool}}`
- **DPO Preferences (`preference/dpo_preference_pairs.jsonl`)**:
  `{"prompt": str, "chosen": str, "rejected": str, "metadata": {"provenance_tier": str, "human_validated": bool, "rubric_version": str, ...}}`
- **Recursive Corrections (`recursive_learning/umkm_recursive_corrected_v*.jsonl`)**:
  `{"prompt": str, "corrected_output": str, "metadata": {"id_umkm": str, "error_category": str, "all_traps": list[str], "pipeline_version": str, "review_status": "pending_human_review|approved_by_human|rejected_by_human", "human_validated": bool}}`
