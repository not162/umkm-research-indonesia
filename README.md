# UMKM Post-Training, Classical Optimization, Data Fusion & ML/DL Research (Indonesia)

Modular, reproducible research engineering repository for Indonesian MSME (**UMKM**) financial analysis, post-training alignment (**Phase 0–9**, Google Colab NVIDIA T4), **Classical Algorithms** (Constrained Optimization & Graph Search), **Multi-Source Data Fusion**, **Shannon Entropy & Noise Analysis**, as well as **Classical ML** (`scikit-learn`, `XGBoost`) and **Deep Learning** (**PyTorch** & **TensorFlow**).

- **Development & CPU Orchestration**: Antigravity IDE (`umkm-post-training/`, configurable `UMKM_DATA_ROOT`)
- **Remote GPU Training & LLM Inference**: Google Colab NVIDIA T4 (`16 GB` nominal / `14.56 GB` usable VRAM, Turing `SM 7.5` using `float16` QLoRA)
- **Original Source Preservation**: [post_train_umkm_v2.ipynb](post_train_umkm_v2.ipynb) and all raw `.xlsx` / `hasil_result/` datasets remain immutable.

---

## Project Structure

```text
umkm-research/
├── README.md
├── LICENSE
├── .gitignore
├── post_train_umkm_v2.ipynb                     # Preserved original Colab notebook (immutable)
└── umkm-post-training/                          # Refactored modular Python package & research pipeline
    ├── README.md
    ├── pyproject.toml
    ├── requirements-colab.txt
    ├── assets/images/                           # Generated PNG research figures
    ├── configs/                                 # JSON configs (QLoRA, T4 hardware, benchmarks, languages)
    ├── docs/                                    # MASTER_TOC, MIGRATION_REPORT, DATA_DICTIONARY, T4 guide
    ├── notebooks/
    │   ├── post-train-umkm.ipynb                # Colab T4 Phase 0-9 orchestration notebook
    │   ├── umkm_fusion_entropy_ml.ipynb         # Fusion, Shannon entropy, noise, classical & PyTorch/TF notebook
    │   └── migration_validation.ipynb           # Local CPU validation notebook
    ├── scripts/                                 # CLI pipelines (inspect, validate, baseline, prepare_sft, ml, train, eval, export)
    ├── src/umkm_post_training/
    │   ├── config/                              # Env path abstraction & Pydantic config validation
    │   ├── data/                                # Discovery, CSV/XLSX/JSONL/gspread loaders, schema, quality, provenance
    │   ├── datasets/                            # Zero-leakage entity splits, ID/EN/SU/JV SFT, DPO pairs, tokenization
    │   ├── recursive/                           # Failure detection, error taxonomy, review gate, immutable versioning
    │   ├── evaluation/                          # Model-independent financial, numerical, multilingual, safety & regression eval
    │   ├── training/                            # T4 hardware preflight, QLoRA, SFT/DPO wrappers, checkpoint & OOM recovery
    │   ├── classical/                           # SLSQP & PGD Optimization, BFS / DFS / Dijkstra / A* Graph Search
    │   ├── fusion/                              # Multi-source fusion, Shannon entropy, Mutual Info, KL divergence & noise
    │   ├── ml/                                  # scikit-learn, XGBoost, PyTorch MLP, TensorFlow MLP & Matplotlib/Seaborn plots
    │   └── reporting/                           # Truthful Model Card, Dataset Card & Research Report generators
    └── tests/                                   # Automated CPU unit test suite (pytest)
```

---

## Visualisasi Riset & Analisis Gambar

Semua grafik di bawah ini dihasilkan langsung dari data UMKM riil (`13.564` entitas primer, `7.233` transaksi Pondok Gede, `2.029` transaksi promosi, dan `250` survei pemilik) melalui `python umkm-post-training/scripts/run_classical_fusion_ml.py`.

### 1. Shannon Entropy, Mutual Information & Noise Drift

![Shannon Entropy and Noise Drift](umkm-post-training/assets/images/01_shannon_entropy_and_noise.png)

- `omset` memiliki entropi Shannon `3.9986 bits` dengan **Mutual Information tertinggi** (`0.2941 bits`) terhadap status kesehatan profit (`healthy_profit`), diikuti `aset` (`0.0299 bits`).
- Injeksi noise Gaussian + dropout bertahap (`0% -> 30%`) menggeser entropi `omset` (`3.9986 -> 3.5765 bits`) dan menaikkan `KL divergence` secara monoton hingga `0.0614 bits`.

### 2. Classical Optimization (SLSQP & PGD) & UMKM Ecosystem Graph Search

![Classical Optimization and Graph Search](umkm-post-training/assets/images/02_classical_optimization_and_graph.png)

- **Constrained Optimization**: Baik **SLSQP** (`8` iterasi) maupun **Projected Gradient Descent** (`54` iterasi) konvergen ke optimum yang sama (`objective = -2.86678`, `expected ROI = 3.2043`, `risk = 0.8216`) dengan bobot terbesar pada sektor `Jasa` (`0.1923`) dan `Perdagangan` (`0.1887`).
- **Graph Search**: Pada graf ekosistem UMKM (`17` simpul, `56` sisi berarah), **Dijkstra** dan **A\*** menemukan jalur berbiaya terendah (`0.7634`), lebih optimal dibanding **BFS/DFS** unweighted (`1.1078`).

### 3. Multi-Source Data Fusion & Audit Anomali Akuntansi

![Data Fusion and Anomalies](umkm-post-training/assets/images/03_data_fusion_and_anomalies.png)

- Audit kualitas data mengidentifikasi `12.025` baris dengan anomali akuntansi (`biaya_karyawan > omset` padahal `laba > 0`), `1.192` baris rugi (`laba < 0`), `141` baris `omset <= 0`, dan `129` baris `laba > omset`.
- Data Fusion mengintegrasikan `13.564` baris primer bersama data Pondok Gede, Promosi, dan Survei menjadi `27` fitur terstruktur tanpa kebocoran target (`fit_priors_on_df=train_df`).

### 4. Perbandingan Classical ML (Sklearn, XGBoost) vs Deep Learning (PyTorch & TensorFlow)

![ML and DL Model Comparison](umkm-post-training/assets/images/04_ml_dl_model_comparison.png)

| Model / Framework | Accuracy | F1-Score | ROC-AUC | PR-AUC | Status Lingkungan Lokal |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `DummyMajority` | `0.8896` | `0.9416` | `0.5000` | `0.8896` | `PASSED` |
| `LogisticRegression` | `0.9760` | `0.9863` | `0.9998` | `1.0000` | `PASSED` |
| `RandomForest` | `0.9992` | `0.9996` | `0.9999` | `1.0000` | `PASSED` |
| `XGBoost` | `0.9992` | `0.9996` | `1.0000` | `1.0000` | `PASSED` |
| `PyTorch_MLP` (`torch.nn`) | `0.9421` | `0.9664` | `0.9961` | `0.9995` | `PASSED` |
| `TensorFlow_MLP` (`tf.keras`) | `—` | `—` | `—` | `—` | `BLOCKED` (konflik lokal `tensorflow` + `tf-nightly`; siap di Colab) |

### 5. Ketahanan Terhadap Noise & Confusion Matrix

![Noise Robustness and Confusion Matrix](umkm-post-training/assets/images/05_noise_robustness_and_confusion.png)

- `PyTorch_MLP` menunjukkan stabilitas tertinggi terhadap degradasi noise fitur `0% -> 30%` (F1 `0.9664 -> 0.9658`, delta `-0.0006`), sedangkan tree ensemble (`RandomForest` / `XGBoost`) turun dari `0.9996` menjadi `0.9715`–`0.9716`.
- `RandomForest` pada data uji bersih (`1.331` sampel entitas terisolasi) memperoleh confusion matrix `[[147, 0], [1, 1183]]`.

---

## Quickstart

```bash
cd umkm-post-training
cp .env.example .env
pip install --no-build-isolation --no-deps -e .
pytest -v

# Jalankan Pipeline Phase 0-9 (CPU orchestration)
python scripts/inspect_project.py
python scripts/validate_data.py
python scripts/prepare_sft.py
python scripts/run_classical_fusion_ml.py --epochs 12
python scripts/export_artifacts.py
```

Untuk eksekusi LLM Post-Training (`Qwen/Qwen2.5-1.5B-Instruct`, QLoRA 4-bit NF4 `float16`), sinkronkan ke Google Colab **Tesla T4** menggunakan [umkm-post-training/notebooks/post-train-umkm.ipynb](umkm-post-training/notebooks/post-train-umkm.ipynb) dan ikuti [umkm-post-training/docs/T4_RUNTIME_GUIDE.md](umkm-post-training/docs/T4_RUNTIME_GUIDE.md).
