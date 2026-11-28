"""CLI Phase 7: Hardware preflight, QLoRA compatibility check, and optional T4 training."""

from __future__ import annotations

import argparse
import json
import sys

from umkm_post_training.config.loader import load_all_configs, resolve_paths, set_global_seed
from umkm_post_training.training.dpo import run_dpo_training
from umkm_post_training.training.hardware import run_hardware_preflight
from umkm_post_training.training.qlora import validate_qlora_settings
from umkm_post_training.training.sft import run_sft_training


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 7 T4 preflight and optional SFT/DPO training.")
    parser.add_argument("--stage", choices=["preflight", "sft", "dpo"], default="preflight")
    parser.add_argument("--execute", action="store_true", help="Actually launch GPU training if preflight PASSES.")
    parser.add_argument("--smoke-test", action="store_true", help="Run 2-step smoke test instead of full epoch.")
    parser.add_argument("--languages", nargs="+", default=["indonesia", "english", "sunda", "jawa"])
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--output-root", type=str, default=None)
    args = parser.parse_args()

    paths = resolve_paths(data_root=args.data_root, output_root=args.output_root)
    paths.ensure_output_dirs()
    configs = load_all_configs(paths.config_dir)
    set_global_seed(configs.post_training.reproducibility.seed)

    preflight = run_hardware_preflight(configs.post_training, configs.hardware, require_cuda=True)
    qlora_check = validate_qlora_settings(configs.post_training, configs.hardware, probe=preflight.probe, require_cuda=True)

    train_dir = paths.output_root / "training"
    preflight_path = train_dir / "preflight_report.json"
    preflight_path.write_text(json.dumps(qlora_check, indent=2), encoding="utf-8")
    print(f"[PHASE 7] Preflight status={qlora_check['status']} | Est VRAM={qlora_check['estimated_vram_gb']} GB")

    if args.stage == "preflight" or not args.execute:
        if args.stage != "preflight":
            print("[PHASE 7] --execute not set; stopping after preflight.")
        return 0

    if qlora_check["status"] != "READY":
        print(f"[PHASE 7] BLOCKED: {qlora_check['issues']}")
        return 1

    if args.stage == "sft":
        sft_files = [paths.output_root / "datasets" / lang / f"sft_dataset_{lang}.jsonl" for lang in args.languages]
        result = run_sft_training(
            sft_paths=sft_files,
            post_config=configs.post_training,
            hw_config=configs.hardware,
            output_dir=train_dir,
            checkpoint_dir=paths.checkpoint_root / "sft",
            cache_dir=paths.model_cache,
            smoke_test=args.smoke_test,
        )
    else:
        dpo_file = paths.output_root / "preference" / "dpo_preference_pairs.jsonl"
        result = run_dpo_training(
            dpo_path=dpo_file,
            post_config=configs.post_training,
            hw_config=configs.hardware,
            output_dir=train_dir,
            checkpoint_dir=paths.checkpoint_root / "dpo",
            cache_dir=paths.model_cache,
            smoke_test=args.smoke_test,
        )

    out_summary = train_dir / f"{args.stage}_training_summary.json"
    out_summary.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[PHASE 7] Training result saved: {out_summary} (status={result.get('status')})")
    return 0 if result.get("status") == "PASSED" else 1


if __name__ == "__main__":
    sys.exit(main())
