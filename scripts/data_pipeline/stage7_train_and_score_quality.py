"""Stage 7: Resumable Paloma-aligned fastText quality classifier training and streaming scoring."""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import random
import shutil
import tempfile
import time
from collections import Counter
from pathlib import Path

import fasttext
import numpy as np
import tiktoken
from tqdm import tqdm

from cs336_data.common import detect_effective_cpus
from cs336_data.quality import score_positive_probability, train_fasttext_quality_classifier

try:
    from isal import igzip as _gz_mod
except ImportError:
    _gz_mod = gzip


def _open_gz_rt(path: Path):
    return _gz_mod.open(path, "rt", encoding="utf-8")


def _open_gz_wt(path: Path, compresslevel: int = 2):
    return _gz_mod.open(path, "wt", encoding="utf-8", compresslevel=compresslevel)


def _atomic_write_json(path: Path, data: dict | list) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def _atomic_savez(path: Path, **arrays: np.ndarray) -> None:
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def _format_ft_line(label: str, text: str, max_chars: int = 8000) -> str:
    cleaned = " ".join(text[:max_chars].splitlines()).strip()
    return f"__label__{label} {cleaned}\n"


def decode_paloma_docs(valid_bin: Path, eos_token_id: int = 50256) -> list[str]:
    """Decode all documents from a GPT-2 uint16 validation .bin file."""
    enc = tiktoken.get_encoding("gpt2")
    tokens = np.fromfile(valid_bin, dtype=np.uint16)
    eos_positions = np.flatnonzero(tokens == eos_token_id)

    docs: list[str] = []
    start = 0
    for end in eos_positions:
        if end > start:
            text = enc.decode(tokens[start:end].tolist()).strip()
            if text:
                docs.append(text)
        start = int(end) + 1
    if start < len(tokens):
        text = enc.decode(tokens[start:].tolist()).strip()
        if text:
            docs.append(text)
    return docs


def sample_cc_docs(input_dir: Path, max_samples: int, seed: int = 42) -> list[str]:
    """Reservoir-sample document texts from .jsonl.gz shards."""
    rng = random.Random(seed)
    shards = sorted(input_dir.glob("*.jsonl.gz"))
    reservoir: list[str] = []
    seen = 0
    for shard in shards:
        with _open_gz_rt(shard) as f:
            for line in f:
                text = json.loads(line).get("text", "").strip()
                if not text:
                    continue
                seen += 1
                if len(reservoir) < max_samples:
                    reservoir.append(text)
                else:
                    j = rng.randrange(seen)
                    if j < max_samples:
                        reservoir[j] = text
    return reservoir


def train_paloma_classifier(
    valid_bin: Path,
    cc_input_dir: Path,
    output_model_path: Path,
    *,
    neg_multiplier: int = 5,
    val_fraction: float = 0.2,
    epoch: int = 5,
    lr: float = 0.1,
    dim: int = 64,
    word_ngrams: int = 2,
    min_count: int = 2,
    thread: int | None = 2,
    resume: bool = True,
    seed: int = 42,
) -> dict:
    """Train a binary fastText classifier distinguishing Paloma C4-100 docs from random CC docs."""
    metrics_path = output_model_path.with_suffix(".metrics.json")
    if resume and output_model_path.exists() and metrics_path.exists():
        try:
            return json.loads(metrics_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass

    rng = random.Random(seed)
    pos_docs = decode_paloma_docs(valid_bin)
    if not pos_docs:
        raise ValueError(f"No documents decoded from {valid_bin}")

    neg_docs = sample_cc_docs(
        cc_input_dir, max_samples=max(len(pos_docs) * neg_multiplier, 100), seed=seed
    )
    if not neg_docs:
        raise ValueError(f"No negative documents found in {cc_input_dir}")

    rng.shuffle(pos_docs)
    rng.shuffle(neg_docs)

    pos_split = max(1, int(len(pos_docs) * (1.0 - val_fraction)))
    neg_split = max(1, int(len(neg_docs) * (1.0 - val_fraction)))

    train_lines = [_format_ft_line("paloma", d) for d in pos_docs[:pos_split]] + [
        _format_ft_line("cc", d) for d in neg_docs[:neg_split]
    ]
    dev_lines = [_format_ft_line("paloma", d) for d in pos_docs[pos_split:]] + [
        _format_ft_line("cc", d) for d in neg_docs[neg_split:]
    ]
    rng.shuffle(train_lines)

    with tempfile.TemporaryDirectory() as tmpdir:
        train_txt = Path(tmpdir) / "train.txt"
        dev_txt = Path(tmpdir) / "dev.txt"
        train_txt.write_text("".join(train_lines), encoding="utf-8")
        dev_txt.write_text("".join(dev_lines), encoding="utf-8")

        tmp_model = output_model_path.with_suffix(output_model_path.suffix + ".tmp")
        train_fasttext_quality_classifier(
            train_file=train_txt,
            output_model_path=tmp_model,
            lr=lr,
            epoch=epoch,
            word_ngrams=word_ngrams,
            dim=dim,
            min_count=min_count,
            thread=thread,
        )
        tmp_model.replace(output_model_path)

        metrics: dict[str, float | int] = {
            "num_pos_train": pos_split,
            "num_neg_train": neg_split,
            "num_pos_dev": len(pos_docs) - pos_split,
            "num_neg_dev": len(neg_docs) - neg_split,
        }
        if dev_lines:
            model = fasttext.load_model(str(output_model_path))
            n_eval, prec, rec = model.test(str(dev_txt))
            metrics["dev_samples"] = int(n_eval)
            metrics["dev_precision_at_1"] = round(float(prec), 4)
            metrics["dev_recall_at_1"] = round(float(rec), 4)

    _atomic_write_json(metrics_path, metrics)
    return metrics


def _score_shard_worker(
    args_tuple: tuple[Path, Path, Path, Path, Path | None, float, bool],
) -> Path:
    """Score one shard and persist compact (scores, est_tokens, domains) atomically for resume."""
    (
        shard_path,
        npz_path,
        dom_path,
        paloma_model_path,
        general_model_path,
        alpha,
        resume,
    ) = args_tuple
    if resume and npz_path.exists() and dom_path.exists():
        return shard_path

    scores: list[float] = []
    est_tokens_list: list[int] = []
    domains: list[str] = []

    with _open_gz_rt(shard_path) as f:
        for line in f:
            doc = json.loads(line)
            text = doc["text"]
            s_paloma = score_positive_probability(
                text, paloma_model_path, positive_label="paloma"
            )
            if general_model_path is not None:
                s_qual = score_positive_probability(
                    text, general_model_path, positive_label="wiki"
                )
                score = alpha * s_paloma + (1.0 - alpha) * s_qual
            else:
                score = s_paloma
            scores.append(score)
            est_tokens_list.append(max(1, int(len(text.split()) * 1.33)))
            domains.append(doc.get("domain", ""))

    _atomic_savez(
        npz_path,
        scores=np.asarray(scores, dtype=np.float32),
        est_tokens=np.asarray(est_tokens_list, dtype=np.int32),
    )
    _atomic_write_json(dom_path, domains)
    return shard_path


def score_and_select_documents(
    input_dir: Path,
    output_dir: Path,
    paloma_model_path: Path,
    *,
    general_model_path: Path | None = None,
    alpha: float = 0.85,
    score_threshold: float | None = None,
    target_tokens: int | None = None,
    max_domain_fraction: float | None = 0.05,
    num_workers: int | None = None,
    resume: bool = True,
    keep_checkpoints: bool = False,
) -> dict:
    """Resumable two-pass streaming quality scoring & selection."""
    stats_path = output_dir / "scoring_stats.json"
    if resume and stats_path.exists():
        try:
            cached = json.loads(stats_path.read_text(encoding="utf-8"))
            if list(output_dir.glob("selected_*.jsonl.gz")) or cached.get("selected_docs") == 0:
                return cached
        except (OSError, json.JSONDecodeError):
            pass

    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    shards = sorted(input_dir.glob("*.jsonl.gz"))
    if not shards:
        raise FileNotFoundError(f"No .jsonl.gz shards found in {input_dir}")

    ckpt_dir = output_dir / "_ckpt_stage7"
    if not resume and ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Pass 1: Resumable per-shard parallel scoring
    npz_paths = [ckpt_dir / f"score_{idx:05d}.npz" for idx in range(len(shards))]
    dom_paths = [ckpt_dir / f"score_{idx:05d}.domains.json" for idx in range(len(shards))]
    jobs = [
        (
            shards[idx],
            npz_paths[idx],
            dom_paths[idx],
            paloma_model_path,
            general_model_path,
            alpha,
            resume,
        )
        for idx in range(len(shards))
    ]
    pending_jobs = [j for j in jobs if not (resume and j[1].exists() and j[2].exists())]
    workers = num_workers or max(1, min(detect_effective_cpus(), max(1, len(pending_jobs))))

    if pending_jobs:
        if workers == 1 or len(pending_jobs) <= 1:
            for job in tqdm(
                pending_jobs,
                initial=len(jobs) - len(pending_jobs),
                total=len(jobs),
                desc="Stage 7 Pass 1 (Scoring)",
            ):
                _score_shard_worker(job)
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
                futures = [executor.submit(_score_shard_worker, job) for job in pending_jobs]
                for fut in tqdm(
                    concurrent.futures.as_completed(futures),
                    initial=len(jobs) - len(pending_jobs),
                    total=len(jobs),
                    desc="Stage 7 Pass 1 (Scoring)",
                ):
                    fut.result()

    # Load compact scoring metadata
    score_chunks: list[np.ndarray] = []
    token_chunks: list[np.ndarray] = []
    domains_all: list[str] = []
    for npz_p, dom_p in zip(npz_paths, dom_paths):
        with np.load(npz_p) as data:
            score_chunks.append(data["scores"])
            token_chunks.append(data["est_tokens"])
        domains_all.extend(json.loads(dom_p.read_text(encoding="utf-8")))

    scores_arr = np.concatenate(score_chunks) if score_chunks else np.empty(0, dtype=np.float32)
    tokens_arr = np.concatenate(token_chunks) if token_chunks else np.empty(0, dtype=np.int32)
    del score_chunks, token_chunks

    n_docs = len(scores_arr)
    order = np.argsort(-scores_arr, kind="mergesort")

    keep_mask = np.zeros(n_docs, dtype=bool)
    domain_tokens: Counter[str] = Counter()
    total_est_tokens = 0
    selected_count = 0
    min_selected_score: float | None = None
    cap_per_domain = (
        int(target_tokens * max_domain_fraction)
        if (target_tokens is not None and max_domain_fraction is not None)
        else None
    )

    for idx_np in order:
        idx = int(idx_np)
        score = float(scores_arr[idx])
        if score_threshold is not None and score < score_threshold:
            break
        est_tokens = int(tokens_arr[idx])
        domain = domains_all[idx]
        if cap_per_domain is not None and domain and domain_tokens[domain] >= cap_per_domain:
            continue
        keep_mask[idx] = True
        domain_tokens[domain] += est_tokens
        total_est_tokens += est_tokens
        selected_count += 1
        min_selected_score = score
        if target_tokens is not None and total_est_tokens >= target_tokens:
            break

    # Pass 2: Stream input shards and write selected docs atomically
    for old in output_dir.glob("selected_*.jsonl.gz*"):
        old.unlink(missing_ok=True)

    shard_size = 50_000
    out_shard_idx = 0
    out_count = 0
    out_f = None
    out_tmp_path: Path | None = None
    out_final_path: Path | None = None
    global_idx = 0

    for shard in tqdm(shards, desc="Stage 7 Pass 2 (Writing selected shards)"):
        with _open_gz_rt(shard) as f:
            for raw_line in f:
                if keep_mask[global_idx]:
                    doc = json.loads(raw_line)
                    doc["quality_score"] = round(float(scores_arr[global_idx]), 5)
                    if out_f is None or out_count >= shard_size:
                        if out_f is not None and out_tmp_path is not None and out_final_path is not None:
                            out_f.close()
                            out_tmp_path.replace(out_final_path)
                        out_final_path = output_dir / f"selected_{out_shard_idx:04d}.jsonl.gz"
                        out_tmp_path = out_final_path.with_suffix(out_final_path.suffix + ".tmp")
                        out_f = _open_gz_wt(out_tmp_path, compresslevel=2)
                        out_shard_idx += 1
                        out_count = 0
                    out_f.write(json.dumps(doc, ensure_ascii=False) + "\n")
                    out_count += 1
                global_idx += 1

    if out_f is not None and out_tmp_path is not None and out_final_path is not None:
        out_f.close()
        out_tmp_path.replace(out_final_path)

    report = {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "total_scored_docs": n_docs,
        "selected_docs": selected_count,
        "selected_est_tokens": total_est_tokens,
        "min_selected_score": round(min_selected_score, 5) if min_selected_score is not None else None,
        "score_quantiles_p25_p50_p75_p90": (
            [round(float(q), 4) for q in np.percentile(scores_arr, [25, 50, 75, 90])]
            if len(scores_arr)
            else []
        ),
        "top_10_domains_by_est_tokens": domain_tokens.most_common(10),
    }
    _atomic_write_json(stats_path, report)

    if not keep_checkpoints and ckpt_dir.exists():
        shutil.rmtree(ckpt_dir, ignore_errors=True)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 7 resumable fastText quality train & score.")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    p_train = subparsers.add_parser("train", help="Train Paloma-aligned fastText classifier.")
    p_train.add_argument("--valid-bin", type=Path, required=True)
    p_train.add_argument("--cc-input-dir", type=Path, required=True)
    p_train.add_argument("--output-model", type=Path, required=True)
    p_train.add_argument("--neg-multiplier", type=int, default=5)
    p_train.add_argument("--epoch", type=int, default=5)
    p_train.add_argument("--lr", type=float, default=0.1)
    p_train.add_argument("--dim", type=int, default=64)
    p_train.add_argument("--thread", type=int, default=2)
    p_train.add_argument("--no-resume", action="store_true")
    p_train.add_argument("--seed", type=int, default=42)

    p_score = subparsers.add_parser("score", help="Score and select top documents.")
    p_score.add_argument("--input-dir", type=Path, required=True)
    p_score.add_argument("--output-dir", type=Path, required=True)
    p_score.add_argument("--paloma-model", type=Path, required=True)
    p_score.add_argument("--general-model", type=Path, default=None)
    p_score.add_argument("--alpha", type=float, default=0.85)
    p_score.add_argument("--score-threshold", type=float, default=None)
    p_score.add_argument("--target-tokens", type=int, default=None)
    p_score.add_argument("--max-domain-fraction", type=float, default=0.05)
    p_score.add_argument("--num-workers", type=int, default=None)
    p_score.add_argument("--no-resume", action="store_true")
    p_score.add_argument("--keep-checkpoints", action="store_true")

    args = parser.parse_args()
    if args.mode == "train":
        metrics = train_paloma_classifier(
            valid_bin=args.valid_bin,
            cc_input_dir=args.cc_input_dir,
            output_model_path=args.output_model,
            neg_multiplier=args.neg_multiplier,
            epoch=args.epoch,
            lr=args.lr,
            dim=args.dim,
            thread=args.thread,
            resume=not args.no_resume,
            seed=args.seed,
        )
        print(json.dumps(metrics, indent=2))
    else:
        report = score_and_select_documents(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            paloma_model_path=args.paloma_model,
            general_model_path=args.general_model,
            alpha=args.alpha,
            score_threshold=args.score_threshold,
            target_tokens=args.target_tokens,
            max_domain_fraction=args.max_domain_fraction,
            num_workers=args.num_workers,
            resume=not args.no_resume,
            keep_checkpoints=args.keep_checkpoints,
        )
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
