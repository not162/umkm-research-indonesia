"""Centralized configuration, path abstraction, and reproducibility helpers."""

from __future__ import annotations

import importlib
import importlib.util
import json
import logging
import os
import random
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv

from umkm_post_training.config.validator import (
    BenchmarkConfig,
    ConfigBundle,
    HardwareConfig,
    LanguageConfig,
    PostTrainingConfig,
    validate_config_bundle,
)

logger = logging.getLogger(__name__)

CANONICAL_PHASES: list[dict[str, Any]] = [
    {"phase": 0, "title": "Research Governance Setup", "sprints": ["0.1 Research Configuration", "0.2 Environment Validation", "0.3 Reproducibility Standardization", "0.4 Canonical TOC Management"]},
    {"phase": 1, "title": "Data Integration & Manifest Discovery", "sprints": ["1.1 Recursive File Discovery", "1.2 UMKM Dataset Integration", "1.3 Supporting Dataset Integration", "1.4 Schema and Provenance Mapping", "1.5 Dataset Manifest Generation"]},
    {"phase": 2, "title": "Data Quality & Provenance Validation", "sprints": ["2.1 Schema Validation", "2.2 Missing Value Analysis", "2.3 Duplicate Detection", "2.4 Data Leakage Detection", "2.5 Provenance Validation"]},
    {"phase": 3, "title": "Capability Evaluation & Baseline Benchmark", "sprints": ["3.1 Base Model Configuration", "3.2 Financial Reasoning", "3.3 Numerical Accuracy", "3.4 Business Logic", "3.5 Instruction Following", "3.6 Multilingual Benchmark", "3.7 Baseline Archiving"]},
    {"phase": 4, "title": "Supervised Fine-Tuning Dataset Construction", "sprints": ["4.1 Multilingual Preparation", "4.2 Indonesian Processing", "4.3 English Processing", "4.4 Sundanese Processing", "4.5 Javanese Processing", "4.6 Group-Aware Splitting", "4.7 Token Validation", "4.8 SFT Export"]},
    {"phase": 5, "title": "Human Preference Alignment Preparation", "sprints": ["5.1 Human Preference Integration", "5.2 Synthetic Preference Separation", "5.3 Chosen/Rejected Construction", "5.4 Preference Quality Validation", "5.5 DPO Preparation"]},
    {"phase": 6, "title": "Recursive Learning & Failure Analysis", "sprints": ["6.1 Failure Detection", "6.2 Error Classification", "6.3 Root Cause Analysis", "6.4 Corrective Data Generation", "6.5 Human Review", "6.6 Dataset Versioning", "6.7 Iterative Evaluation"]},
    {"phase": 7, "title": "Centralized Training Configuration & Execution Preflight", "sprints": ["7.1 Model-Independent Configuration", "7.2 Configuration JSON", "7.3 Model/Tokenizer Compatibility", "7.4 LoRA/QLoRA Configuration", "7.5 Colab Hardware Preflight", "7.6 Training Readiness"]},
    {"phase": 8, "title": "Anti-Regression Benchmark & Regression Analysis", "sprints": ["8.1 Base vs Post-Trained Evaluation", "8.2 General Capability Preservation", "8.3 Mathematical Regression", "8.4 Safety Regression", "8.5 Multilingual Regression", "8.6 Performance Degradation", "8.7 Acceptance Criteria"]},
    {"phase": 9, "title": "Research Finalization & Artifact Export", "sprints": ["9.1 Benchmark Consolidation", "9.2 Model Card", "9.3 Dataset Card", "9.4 Research Report", "9.5 Reproducibility Audit", "9.6 Artifact Export", "9.7 Final Completion Report"]},
]


class ExecutionMode(str, Enum):
    """Supported execution environments."""

    ANTIGRAVITY = "antigravity"
    COLAB = "colab"


@dataclass(frozen=True)
class ResearchPaths:
    """Resolved workspace, data, output, cache, and checkpoint paths."""

    project_root: Path
    config_dir: Path
    data_root: Path
    output_root: Path
    model_cache: Path
    checkpoint_root: Path
    execution_mode: ExecutionMode

    def ensure_output_dirs(self) -> None:
        """Create standard output subdirectories without touching source data."""
        subdirs = [
            "manifests",
            "data_quality",
            "datasets/indonesia",
            "datasets/english",
            "datasets/sunda",
            "datasets/jawa",
            "preference",
            "recursive_learning",
            "training",
            "checkpoints",
            "benchmarks/baseline",
            "benchmarks/post_training",
            "benchmarks/regression",
            "reports",
            "model_card",
            "logs",
        ]
        for sub in subdirs:
            (self.output_root / sub).mkdir(parents=True, exist_ok=True)
        self.checkpoint_root.mkdir(parents=True, exist_ok=True)
        self.model_cache.mkdir(parents=True, exist_ok=True)


def find_project_root(start: Path | None = None) -> Path:
    """Locate the project root containing pyproject.toml."""
    current = (start or Path(__file__).resolve()).resolve()
    for candidate in [current, *current.parents]:
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return Path.cwd().resolve()


def _resolve_relative(base: Path, raw: str) -> Path:
    p = Path(raw)
    return p.resolve() if p.is_absolute() else (base / p).resolve()


def detect_execution_mode() -> ExecutionMode:
    """Infer execution mode from UMKM_EXECUTION_MODE or Colab environment."""
    raw = os.getenv("UMKM_EXECUTION_MODE", "").strip().lower()
    if raw == ExecutionMode.COLAB.value:
        return ExecutionMode.COLAB
    if raw == ExecutionMode.ANTIGRAVITY.value:
        return ExecutionMode.ANTIGRAVITY
    if "COLAB_RELEASE_TAG" in os.environ or Path("/content/drive").exists():
        return ExecutionMode.COLAB
    return ExecutionMode.ANTIGRAVITY


def resolve_paths(
    project_root: Path | None = None,
    data_root: str | Path | None = None,
    output_root: str | Path | None = None,
    load_dotenv_file: bool = True,
) -> ResearchPaths:
    """Resolve configurable data/output/cache/checkpoint roots via env vars or arguments."""
    root = find_project_root(project_root)
    if load_dotenv_file:
        env_file = root / ".env"
        if env_file.is_file():
            load_dotenv(env_file, override=False)

    mode = detect_execution_mode()
    default_data = "/content/drive/MyDrive/umkm-research" if mode == ExecutionMode.COLAB else ".."

    raw_data = str(data_root) if data_root is not None else os.getenv("UMKM_DATA_ROOT", default_data)
    raw_out = str(output_root) if output_root is not None else os.getenv("UMKM_OUTPUT_ROOT", "result/post_training")
    raw_cache = os.getenv("UMKM_MODEL_CACHE", ".cache/huggingface")
    raw_ckpt = os.getenv("UMKM_CHECKPOINT_ROOT", "result/post_training/checkpoints")

    return ResearchPaths(
        project_root=root,
        config_dir=(root / "configs").resolve(),
        data_root=_resolve_relative(root, raw_data),
        output_root=_resolve_relative(root, raw_out),
        model_cache=_resolve_relative(root, raw_cache),
        checkpoint_root=_resolve_relative(root, raw_ckpt),
        execution_mode=mode,
    )


def set_global_seed(seed: int = 42, deterministic_cudnn: bool = True) -> int:
    """Standardize Python, NumPy, and PyTorch (when installed) random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            if deterministic_cudnn:
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
    logger.info("Global random seed configured: %s", seed)
    return seed


def validate_environment(required_libs: list[str] | None = None) -> dict[str, Any]:
    """Validate Python runtime, core dependencies, and optional GPU/Colab libraries."""
    libs = required_libs or [
        "numpy",
        "pandas",
        "openpyxl",
        "pydantic",
        "psutil",
        "sklearn",
    ]
    optional_libs = ["torch", "transformers", "datasets", "peft", "trl", "bitsandbytes", "groq", "gspread"]

    def _probe(names: list[str]) -> dict[str, str]:
        status: dict[str, str] = {}
        for name in names:
            status[name] = "Available" if importlib.util.find_spec(name) is not None else "Missing"
        return status

    required_status = _probe(libs)
    optional_status = _probe(optional_libs)

    return {
        "python_version": sys.version.split()[0],
        "platform": sys.platform,
        "execution_mode": detect_execution_mode().value,
        "required_libraries": required_status,
        "optional_libraries": optional_status,
        "all_required_available": all(v == "Available" for v in required_status.values()),
        "groq_api_key_configured": bool(os.getenv("GROQ_API_KEY", "").strip()),
        "hf_token_configured": bool(os.getenv("HF_TOKEN", "").strip()),
    }


def load_json_config(path: Path) -> dict[str, Any]:
    """Read a JSON configuration file safely."""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_all_configs(config_dir: Path | None = None) -> ConfigBundle:
    """Load and validate all four canonical JSON configs into typed Pydantic models."""
    cdir = config_dir or (find_project_root() / "configs")
    post_raw = load_json_config(cdir / "final_post_training_config.json")
    hw_raw = load_json_config(cdir / "hardware_config.json")
    bench_raw = load_json_config(cdir / "benchmark_config.json")
    lang_raw = load_json_config(cdir / "language_config.json")

    return validate_config_bundle(
        PostTrainingConfig.model_validate(post_raw),
        HardwareConfig.model_validate(hw_raw),
        BenchmarkConfig.model_validate(bench_raw),
        LanguageConfig.model_validate(lang_raw),
    )
