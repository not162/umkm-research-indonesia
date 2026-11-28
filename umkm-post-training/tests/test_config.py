"""Tests for configuration loading, schema validation, path abstraction, and TOC integrity."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from umkm_post_training.config.loader import (
    CANONICAL_PHASES,
    ExecutionMode,
    load_all_configs,
    resolve_paths,
    set_global_seed,
    validate_environment,
)
from umkm_post_training.config.validator import DPOHyperparams, validate_canonical_toc


def test_load_all_configs_valid() -> None:
    paths = resolve_paths()
    bundle = load_all_configs(paths.config_dir)
    assert bundle.post_training.model.base_model_id == "Qwen/Qwen2.5-1.5B-Instruct"
    assert bundle.post_training.quantization.bnb_4bit_quant_type == "nf4"
    assert bundle.post_training.quantization.bnb_4bit_compute_dtype == "float16"
    assert bundle.hardware.nominal_vram_gb == 16.0
    assert bundle.benchmark.strict_no_simulation is True
    assert set(bundle.language.supported_languages) == {"indonesia", "english", "sunda", "jawa"}


def test_canonical_toc_has_exactly_ten_phases() -> None:
    phases = validate_canonical_toc(CANONICAL_PHASES)
    assert phases == list(range(10))

    with pytest.raises(ValueError):
        validate_canonical_toc(CANONICAL_PHASES[:-1])


def test_dpo_prompt_length_validation() -> None:
    with pytest.raises(ValidationError):
        DPOHyperparams(
            beta=0.1,
            max_prompt_length=512,
            max_length=512,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=8,
            num_train_epochs=1,
        )


def test_path_abstraction_respects_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("UMKM_EXECUTION_MODE", "antigravity")
    monkeypatch.setenv("UMKM_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("UMKM_OUTPUT_ROOT", str(tmp_path / "out"))

    paths = resolve_paths(load_dotenv_file=False)
    assert paths.execution_mode == ExecutionMode.ANTIGRAVITY
    assert paths.data_root == (tmp_path / "data").resolve()
    assert paths.output_root == (tmp_path / "out").resolve()


def test_seed_and_env_validation() -> None:
    assert set_global_seed(42) == 42
    env = validate_environment()
    assert env["all_required_available"] is True
