"""Stage 7: Train Paloma-aligned fastText quality classifier and score/select top documents."""

from __future__ import annotations

import argparse
import gzip
import json
import random
import tempfile
import time
from collections import Counter
from pathlib import Path

import fasttext
import numpy as np
import tiktoken
from tqdm import tqdm

from cs336_data.quality import score_positive_probability, train_fasttext_quality_classifier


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
        with gzip.open(shard, "rt", encoding="utf-8") as f:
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
    seed: int = 42,
) -> dict:
    """Train a binary fastText classifier distinguishing Paloma C4-100 docs from random CC docs."""
    rng = random.Random(seed)
    pos_docs = decode_paloma_docs(valid_bin)
    if not pos_docs:
        raise ValueError(f"No documents decoded from {valid_bin}")

    neg_docs = sample_cc_docs(cc_input_dir, max_samples=max(len(pos_docs) * neg_multiplier, 100), seed=seed)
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

        train_fasttext_quality_classifier(
            train_file=train_txt,
            output_model_path=output_model_path,
            lr=lr,
            epoch=epoch,
            word_ngrams=word_ngrams,
            dim=dim,
            min_count=min_count,
        )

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

    return metrics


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
) -> dict:
    """Score deduplicated documents and select top-quality subset by threshold or token budget."""
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    shards = sorted(input_dir.glob("*.jsonl.gz"))
    if not shards:
        raise FileNotFoundError(f"No .jsonl.gz shards found in {input_dir}")

    scored_docs: list[tuple[float, int, dict]] = []
    for shard in tqdm(shards, desc="Stage 7 Scoring"):
        with gzip.open(shard, "rt", encoding="utf-8") as f:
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

                doc["quality_score"] = round(score, 5)
                # Fast ~1.33 tokens/word estimate for budget selection
                est_tokens = max(1, int(len(text.split()) * 1.33))
                scored_docs.append((score, est_tokens, doc))

    # Sort descending by quality score
    scored_docs.sort(key=lambda x: x[0], reverse=True)

    selected: list[dict] = []
    domain_tokens: Counter[str] = Counter()
    total_est_tokens = 0
    cap_per_domain = (
        int(target_tokens * max_domain_fraction)
        if (target_tokens is not None and max_domain_fraction is not None)
        else None
    )

    for score, est_tokens, doc in scored_docs:
        if score_threshold is not None and score < score_threshold:
            break
        domain = doc.get("domain", "")
        if cap_per_domain is not None and domain and domain_tokens[domain] >= cap_per_domain:
            continue
        selected.append(doc)
        domain_tokens[domain] += est_tokens
        total_est_tokens += est_tokens
        if target_tokens is not None and total_est_tokens >= target_tokens:
            break

    shard_size = 50_000
    for shard_idx, start in enumerate(range(0, len(selected), shard_size)):
        out_shard = output_dir / f"selected_{shard_idx:04d}.jsonl.gz"
        with gzip.open(out_shard, "wt", encoding="utf-8", compresslevel=3) as out_f:
            for doc in selected[start : start + shard_size]:
                out_f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    scores_arr = np.array([x[0] for x in scored_docs], dtype=np.float32) if scored_docs else np.array([])
    report = {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "total_scored_docs": len(scored_docs),
        "selected_docs": len(selected),
        "selected_est_tokens": total_est_tokens,
        "min_selected_score": round(selected[-1]["quality_score"], 5) if selected else None,
        "score_quantiles_p25_p50_p75_p90": (
            [round(float(q), 4) for q in np.percentile(scores_arr, [25, 50, 75, 90])]
            if len(scores_arr)
            else []
        ),
        "top_10_domains_by_est_tokens": domain_tokens.most_common(10),
    }
    (output_dir / "scoring_stats.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 7 fastText quality classifier train & score.")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    p_train = subparsers.add_parser("train", help="Train Paloma-aligned fastText classifier.")
    p_train.add_argument("--valid-bin", type=Path, required=True)
    p_train.add_argument("--cc-input-dir", type=Path, required=True)
    p_train.add_argument("--output-model", type=Path, required=True)
    p_train.add_argument("--neg-multiplier", type=int, default=5)
    p_train.add_argument("--epoch", type=int, default=5)
    p_train.add_argument("--lr", type=float, default=0.1)
    p_train.add_argument("--dim", type=int, default=64)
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
        )
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
