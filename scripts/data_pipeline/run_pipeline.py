"""End-to-end resumable orchestrator for Stages 1-8 Common Crawl data cleaning pipeline."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

# Allow running directly via `python scripts/data_pipeline/run_pipeline.py`
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.data_pipeline.stage1_to_5_filter_wets import FilterConfig, run_filter_pipeline
from scripts.data_pipeline.stage6_dedup_and_decontaminate import run_dedup_and_decontamination
from scripts.data_pipeline.stage7_train_and_score_quality import (
    score_and_select_documents,
    train_paloma_classifier,
)
from scripts.data_pipeline.stage8_shuffle_and_tokenize import shuffle_and_tokenize


def _log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def run_end_to_end(
    input_dir: Path,
    work_dir: Path,
    valid_bin: Path,
    *,
    max_files: int | None = None,
    num_workers: int | None = None,
    en_threshold: float = 0.80,
    strict_c4_lines: bool = False,
    nsfw_threshold: float = 0.80,
    toxic_threshold: float = 0.80,
    skip_harmful: bool = False,
    max_line_freq: int = 3,
    jaccard_threshold: float = 0.80,
    decontam_ngrams: int = 13,
    checkpoint_every: int = 50,
    target_tokens: int | None = 3_500_000_000,
    score_threshold: float | None = None,
    max_domain_fraction: float | None = 0.05,
    resume: bool = True,
    seed: int = 42,
) -> dict:
    """Run Stages 1-8 with full checkpoint/resume support across every stage and shard."""
    t_total = time.perf_counter()
    work_dir.mkdir(parents=True, exist_ok=True)

    stage1_5_dir = work_dir / "stage1_5"
    stage6_dir = work_dir / "stage6"
    stage7_dir = work_dir / "stage7"
    paloma_model = work_dir / "paloma_classifier.bin"
    output_bin = work_dir / "train_clean.bin"

    _log(
        f"Starting pipeline: input={input_dir}, work_dir={work_dir}, "
        f"max_files={max_files}, strict_c4_lines={strict_c4_lines}, resume={resume}"
    )

    # Stages 1-5
    _log("=== Stages 1-5: Filtering raw CC WET files ===")
    cfg = FilterConfig(
        en_threshold=en_threshold,
        strict_c4_lines=strict_c4_lines,
        nsfw_threshold=nsfw_threshold,
        toxic_threshold=toxic_threshold,
        skip_harmful=skip_harmful,
    )
    r15 = run_filter_pipeline(
        input_dir=input_dir,
        output_dir=stage1_5_dir,
        config=cfg,
        max_files=max_files,
        num_workers=num_workers,
        resume=resume,
    )
    _log(
        f"Stages 1-5 done in {r15['elapsed_seconds']}s: "
        f"kept {r15['counts'].get('kept_docs', 0)} docs (retention={r15['retention_rate']})"
    )

    # Stage 6
    _log("=== Stage 6: Deduplication & Validation Decontamination ===")
    r6 = run_dedup_and_decontamination(
        input_dir=stage1_5_dir,
        output_dir=stage6_dir,
        valid_bin=valid_bin,
        max_line_freq=max_line_freq,
        jaccard_threshold=jaccard_threshold,
        decontam_ngrams=decontam_ngrams,
        num_workers=num_workers,
        resume=resume,
        checkpoint_every=checkpoint_every,
        seed=seed,
    )
    _log(
        f"Stage 6 done in {r6['elapsed_seconds']}s: "
        f"kept {r6['counts'].get('kept_docs', 0)} docs "
        f"(decontam={r6['counts'].get('drop_validation_contaminated', 0)}, "
        f"fuzzy_dup={r6['counts'].get('drop_minhash_fuzzy_dup', 0)})"
    )

    # Stage 7a: Train Paloma classifier
    _log("=== Stage 7a: Training Paloma-aligned fastText classifier ===")
    r7_train = train_paloma_classifier(
        valid_bin=valid_bin,
        cc_input_dir=stage6_dir,
        output_model_path=paloma_model,
        thread=num_workers or 2,
        resume=resume,
        seed=seed,
    )
    _log(
        f"Stage 7a done: dev P@1={r7_train.get('dev_precision_at_1')}, "
        f"R@1={r7_train.get('dev_recall_at_1')}"
    )

    # Stage 7b: Score & select
    _log("=== Stage 7b: Scoring & selecting top documents ===")
    r7_score = score_and_select_documents(
        input_dir=stage6_dir,
        output_dir=stage7_dir,
        paloma_model_path=paloma_model,
        score_threshold=score_threshold,
        target_tokens=target_tokens,
        max_domain_fraction=max_domain_fraction,
        num_workers=num_workers,
        resume=resume,
    )
    _log(
        f"Stage 7b done in {r7_score['elapsed_seconds']}s: "
        f"selected {r7_score['selected_docs']} docs (~{r7_score['selected_est_tokens']} tokens, "
        f"min_score={r7_score['min_selected_score']})"
    )

    # Stage 8: Global shuffle & GPT-2 tokenization
    _log("=== Stage 8: Global shuffle & GPT-2 uint16 tokenization ===")
    r8 = shuffle_and_tokenize(
        input_dir=stage7_dir,
        output_bin=output_bin,
        seed=seed,
        num_workers=num_workers,
        resume=resume,
    )
    _log(
        f"Stage 8 done in {r8['elapsed_seconds']}s: "
        f"{r8['output_bin']} ({r8['total_tokens']} tokens, {r8['file_size_mb']} MB)"
    )

    summary = {
        "total_elapsed_seconds": round(time.perf_counter() - t_total, 2),
        "stage1_5": r15,
        "stage6": r6,
        "stage7_train": r7_train,
        "stage7_score": r7_score,
        "stage8": r8,
    }
    summary_path = work_dir / "pipeline_summary.json"
    tmp_summary = summary_path.with_suffix(".json.tmp")
    tmp_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    tmp_summary.replace(summary_path)
    _log(f"Pipeline finished in {summary['total_elapsed_seconds']}s. Summary: {summary_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end resumable CC WET cleaning pipeline.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--valid-bin", type=Path, required=True)
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--en-threshold", type=float, default=0.80)
    parser.add_argument("--strict-c4-lines", action="store_true")
    parser.add_argument("--nsfw-threshold", type=float, default=0.80)
    parser.add_argument("--toxic-threshold", type=float, default=0.80)
    parser.add_argument("--skip-harmful", action="store_true")
    parser.add_argument("--max-line-freq", type=int, default=3)
    parser.add_argument("--jaccard-threshold", type=float, default=0.80)
    parser.add_argument("--decontam-ngrams", type=int, default=13)
    parser.add_argument("--checkpoint-every", type=int, default=50)
    parser.add_argument("--target-tokens", type=int, default=3_500_000_000)
    parser.add_argument("--score-threshold", type=float, default=None)
    parser.add_argument("--max-domain-fraction", type=float, default=0.05)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_end_to_end(
        input_dir=args.input_dir,
        work_dir=args.work_dir,
        valid_bin=args.valid_bin,
        max_files=args.max_files,
        num_workers=args.num_workers,
        en_threshold=args.en_threshold,
        strict_c4_lines=args.strict_c4_lines,
        nsfw_threshold=args.nsfw_threshold,
        toxic_threshold=args.toxic_threshold,
        skip_harmful=args.skip_harmful,
        max_line_freq=args.max_line_freq,
        jaccard_threshold=args.jaccard_threshold,
        decontam_ngrams=args.decontam_ngrams,
        checkpoint_every=args.checkpoint_every,
        target_tokens=args.target_tokens,
        score_threshold=args.score_threshold,
        max_domain_fraction=args.max_domain_fraction,
        resume=not args.no_resume,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
