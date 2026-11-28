# UMKM Post-Training & Alignment Research Pipeline (Phase 0-9 + Classical/Fusion/ML/DL)

Modular, reproducible research engineering project migrated from Google Colab (`post_train_umkm_v2.ipynb`) for Indonesian MSME (**UMKM**) financial reasoning, numerical precision, accounting-anomaly detection, multilingual alignment (`indonesia`, `english`, `sunda`, `jawa`), **Classical Algorithms** (Optimization & Graph Search), **Multi-Source Data Fusion**, **Shannon Entropy & Noise Analysis**, and **ML/Deep Learning** (**scikit-learn**, **XGBoost**, **PyTorch**, **TensorFlow**).

- **Development & CPU Orchestration Environment**: Antigravity IDE (local CPU, configurable via `UMKM_DATA_ROOT`).
- **Remote GPU Execution Environment**: Google Colab NVIDIA T4 (`16 GB` nominal / `14.56 GB` usable VRAM, SM `7.5`).
- **Model-Independent Design**: Separates base model, tokenizer, revision, training backend (`trl`), and inference provider (`local_hf` / optional `groq`).

---

## Project Architecture

```text
umkm-post-training/
├── assets/images/          # Generated research visualizations (01..05 PNG)
├── configs/                # Centralized JSON configs (training, hardware, benchmark, language)
├── docs/                   # MASTER_TOC.md, MIGRATION_REPORT.md, DATA_DICTIONARY.md, protocols, T4 guide
├── notebooks/
│   ├── post-train-umkm.ipynb         # Clean Colab T4 Phase 0-9 orchestration
│   ├── umkm_fusion_entropy_ml.ipynb  # Fusion, Shannon entropy, noise, classical & PyTorch/TF notebook
│   └── migration_validation.ipynb    # Local CPU validation notebook
├── src/umkm_post_training/
│   ├── config/             # Path abstraction, env validation, Pydantic config schemas
│   ├── data/               # Discovery, CSV/XLSX/JSONL/gspread loaders, schema, quality, provenance
│   ├── datasets/           # Leakage-free entity splits, ID/EN/SU/JV SFT, DPO, tokenization
│   ├── recursive/          # Failure detection, taxonomy, review gate, immutable versioning
│   ├── evaluation/         # Financial, numerical, multilingual, safety, anti-regression
│   ├── training/           # T4 preflight, QLoRA, SFT/DPO wrappers, checkpoint & OOM recovery
│   ├── classical/          # SLSQP & PGD Optimization; BFS, DFS, Dijkstra, A* Graph Search
│   ├── fusion/             # Multi-source data fusion, Shannon entropy, Mutual Info, KL & noise
│   ├── ml/                 # scikit-learn, XGBoost, PyTorch MLP, TensorFlow MLP & figure plotting
│   └── reporting/          # Truthful Model Card, Dataset Card & Research Report generators
├── scripts/                # CLI runners for Phase 0-9 + run_classical_fusion_ml.py
├── tests/                  # CPU unit tests (pytest)
├── backups/                # Verified immutable backup of original notebook & checksums
└── result/post_training/   # Pipeline outputs (manifests, quality, datasets, ml_experiments, reports)
```

See [docs/MASTER_TOC.md](docs/MASTER_TOC.md) for the single canonical Phase 0-9 Table of Contents.

---

## Visualisasi Riset & Analisis Gambar

### 1. Shannon Entropy, Mutual Information & Noise Drift

![Shannon Entropy and Noise Drift](assets/images/01_shannon_entropy_and_noise.png)

- `omset` mencatat entropi Shannon `3.9986 bits` dengan Mutual Information tertinggi (`0.2941 bits`) terhadap profitabilitas sehat (`healthy_profit`).
- Penambahan noise Gaussian dan dropout fitur (`0% -> 30%`) mengubah distribusi `omset` dengan `KL divergence` meningkat monoton ke `0.0614 bits`.

### 2. Classical Optimization (SLSQP & PGD) & Graph Search (BFS, DFS, Dijkstra, A*)

![Classical Optimization and Graph Search](assets/images/02_classical_optimization_and_graph.png)

- **Optimization**: `SLSQP` (`8` iterasi) dan `ProjectedGradientDescent` (`54` iterasi) mencapai solusi konvergen identik (`objective = -2.86678`, `expected_portfolio_roi = 3.2043`, `risk = 0.8216`).
- **Graph Search**: Pada graf ekosistem UMKM (`17` simpul, `56` sisi), `Dijkstra` dan `A*` menemukan lintasan berbiaya minimum (`0.7634`) dibanding `BFS` dan `DFS` unweighted (`1.1078`).

### 3. Multi-Source Data Fusion & Accounting Anomalies

![Data Fusion and Anomalies](assets/images/03_data_fusion_and_anomalies.png)

- Menggabungkan `13.564` entitas primer dengan `7.233` transaksi Pondok Gede, `2.029` transaksi promosi, dan `250` data survei pemilik (`27` fitur gabungan, fit prior ketat pada train split).

### 4. Classical ML vs PyTorch & TensorFlow Benchmarks

![ML and DL Model Comparison](assets/images/04_ml_dl_model_comparison.png)

- `RandomForest` & `XGBoost`: Accuracy `0.9992`, F1 `0.9996`, ROC-AUC `0.9999`–`1.0000`.
- `LogisticRegression`: Accuracy `0.9760`, F1 `0.9863`, ROC-AUC `0.9998`.
- `PyTorch_MLP`: Accuracy `0.9421`, F1 `0.9664`, ROC-AUC `0.9961`.
- `TensorFlow_MLP`: Terimplementasi di `ml/tabular_models.py`; pada lingkungan Windows lokal dilaporkan jujur sebagai `BLOCKED` karena konflik paket global `tensorflow` + `tf-nightly`, dan berjalan normal di Colab.

### 5. Noise Robustness & Confusion Matrix

![Noise Robustness and Confusion Matrix](assets/images/05_noise_robustness_and_confusion.png)

- `PyTorch_MLP` mempertahankan kestabilan F1 tertinggi saat noise dinaikkan `0% -> 30%` (`0.9664 -> 0.9658`).

---

## Installation & Execution

```bash
cd umkm-post-training
cp .env.example .env
pip install --no-build-isolation --no-deps -e .
pytest -v

# Phase 0-9 + Classical/Fusion/ML/DL Pipeline (CPU safe)
python scripts/inspect_project.py
python scripts/validate_data.py
python scripts/run_baseline.py --provider audit_only
python scripts/prepare_sft.py
python scripts/run_classical_fusion_ml.py --epochs 12
python scripts/run_training.py --stage preflight
python scripts/run_evaluation.py
python scripts/export_artifacts.py
```

---

## Google Colab NVIDIA T4 Instructions

1. Synchronize repository ke Google Drive (`/content/drive/MyDrive/umkm-research/`) atau clone dari GitHub `https://github.com/not162/umkm-research-indonesia.git`.
2. Buka [notebooks/post-train-umkm.ipynb](notebooks/post-train-umkm.ipynb) atau [notebooks/umkm_fusion_entropy_ml.ipynb](notebooks/umkm_fusion_entropy_ml.ipynb) pada runtime **Tesla T4**.
3. Install dependencies Colab:
   ```bash
   pip install -r requirements-colab.txt
   pip install -e . --no-deps
   ```
4. Jalankan T4 preflight, 2-step QLoRA smoke test, evaluasi Base vs Post-Trained, dan ekspor artefak akhir. Lihat [docs/T4_RUNTIME_GUIDE.md](docs/T4_RUNTIME_GUIDE.md).
