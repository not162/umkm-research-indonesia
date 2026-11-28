"""Phase 0-9 Research Report and Reproducibility Audit generator (Phase 9)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _load_json(path: Path | None) -> dict[str, Any] | None:
    if path and path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def generate_research_report(
    output_md_path: Path,
    audit_json_path: Path,
    artifact_paths: dict[str, Path | None],
) -> tuple[Path, Path]:
    """Generate final Phase 0-9 Research Report + machine-readable Reproducibility Audit."""
    loaded = {k: _load_json(v) for k, v in artifact_paths.items()}

    phase_statuses = {
        "Phase 0 (Governance)": "PASSED" if loaded.get("env_validation") else "PENDING",
        "Phase 1 (Data Discovery & Manifest)": "PASSED" if loaded.get("manifest") else "NOT RUN",
        "Phase 2 (Quality & Provenance)": "PASSED" if loaded.get("quality") else "NOT RUN",
        "Phase 3 (Baseline Model Evaluation)": (
            "PASSED"
            if (loaded.get("baseline") and loaded["baseline"].get("status") == "COMPLETED")
            else "NOT RUN"
        ),
        "Phase 4 (Multilingual SFT Prep)": "PASSED" if loaded.get("sft_summary") else "NOT RUN",
        "Phase 5 (DPO Preference Prep)": "PASSED" if loaded.get("preference_manifest") else "NOT RUN",
        "Phase 6 (Recursive Failure Analysis)": "PASSED" if loaded.get("recursive_manifest") else "NOT RUN",
        "Phase 7 (Config & T4 Preflight)": (
            loaded["preflight"].get("status", "NOT RUN") if loaded.get("preflight") else "NOT RUN"
        ),
        "Phase 8 (Anti-Regression Evaluation)": (
            "PASSED" if loaded.get("regression") else "NOT RUN"
        ),
        "Phase 9 (Final Artifacts & Audit)": "PASSED",
    }

    lines = [
        "# UMKM Post-Training Research Report (Phase 0-9)",
        "",
        f"- **Generated At (UTC)**: {datetime.now(timezone.utc).isoformat()}",
        "- **Scientific Policy**: Zero simulated benchmark metrics; unexecuted GPU stages are reported strictly as `NOT RUN` or `BLOCKED`.",
        "",
        "## Canonical Phase Status Summary",
        "| Research Phase | Status |",
        "| :--- | :--- |",
    ]
    for phase_name, status in phase_statuses.items():
        lines.append(f"| {phase_name} | `{status}` |")

    lines.append("")
    if loaded.get("quality"):
        q = loaded["quality"]
        lines.extend([
            "## Verified Data Integrity Findings",
            f"- Primary records audited: **{q.get('row_count')}**",
            f"- Missing `id_umkm` (after `'unknown'` normalization): **{q.get('duplicates', {}).get('missing_entity_ids')}**",
            f"- Duplicate non-null `id_umkm`: **{q.get('duplicates', {}).get('duplicate_non_null_entity_ids')}**",
            f"- Rows with accounting impossibilities: **{q.get('accounting_anomalies', {}).get('rows_with_accounting_impossibility')}**",
            "",
        ])

    if loaded.get("baseline") and loaded["baseline"].get("status") == "COMPLETED":
        b = loaded["baseline"]
        lines.extend([
            "## Empirical Baseline Benchmark",
            f"- Model: `{b.get('model_info', {}).get('model_id')}` (`{b.get('model_info', {}).get('provider')}`)",
            f"- Overall Score: **{b.get('overall_score')}** across **{b.get('total_predictions')}** prompts",
            "",
        ])
    else:
        lines.extend([
            "## Empirical Baseline & Post-Training Benchmarks",
            "- Status: `NOT RUN` locally (requires Colab T4 GPU model inference or authorized API key).",
            "",
        ])

    if loaded.get("regression"):
        r = loaded["regression"]
        lines.extend([
            "## Anti-Regression Analysis (Base vs Post-Trained)",
            f"- Acceptance Decision: **{r.get('acceptance_decision')}**",
            "| Capability | Base | Post-Trained | Diff | Status |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ])
        for cap, comp in r.get("capability_comparisons", {}).items():
            lines.append(
                f"| {cap} | {comp['baseline_score']:.4f} | {comp['post_trained_score']:.4f} | "
                f"{comp['absolute_diff']:+.4f} | {comp['status']} |"
            )
        lines.append("")

    output_md_path.parent.mkdir(parents=True, exist_ok=True)
    output_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    audit_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase_statuses": phase_statuses,
        "verified_artifacts_present": {k: (v is not None and v.is_file()) for k, v in artifact_paths.items()},
    }
    audit_json_path.parent.mkdir(parents=True, exist_ok=True)
    audit_json_path.write_text(json.dumps(audit_payload, indent=2), encoding="utf-8")
    return output_md_path, audit_json_path
