"""Stage 8: Resumable global document shuffle and fast streaming GPT-2 tokenization to uint16 .bin."""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import random
import time
from pathlib import Path

import numpy as np
import tiktoken
from tqdm import tqdm

from cs336_data.common import detect_effective_cpus

try:
    from isal import igzip as _gz_mod
except ImportError:
    _gz_mod = gzip

EOS_TOKEN_ID = 50256
_ENCODER: tiktoken.Encoding | None = None


def _get_encoder() -> tiktoken.Encoding:
    global _ENCODER
    if _ENCODER is None:
        _ENCODER = tiktoken.get_encoding("gpt2")
    return _ENCODER


def _tokenize_chunk(texts: list[str]) -> np.ndarray:
    enc = _get_encoder()
    ids: list[int] = []
    for text in texts:
        ids.extend(enc.encode(text, disallowed_special=()))
        ids.append(EOS_TOKEN_ID)
    return np.asarray(ids, dtype=np.uint16)


def shuffle_and_tokenize(
    input_dir: Path,
    output_bin: Path,
    *,
    seed: int = 42,
    chunk_size: int = 2048,
    num_workers: int | None = None,
    resume: bool = True,
) -> dict:
    """Globally shuffle documents from .jsonl.gz shards and stream-tokenize to np.uint16 .bin."""
    stats_path = output_bin.with_suffix(".stats.json")
    if resume and output_bin.exists() and stats_path.exists():
        try:
            cached = json.loads(stats_path.read_text(encoding="utf-8"))
            if output_bin.stat().st_size == cached.get("total_tokens", -1) * 2:
                return cached
        except (OSError, json.JSONDecodeError):
            pass

    t0 = time.perf_counter()
    shards = sorted(input_dir.glob("*.jsonl.gz"))
    if not shards:
        raise FileNotFoundError(f"No .jsonl.gz shards found in {input_dir}")

    texts: list[str] = []
    for shard in tqdm(shards, desc="Loading selected shards"):
        with _gz_mod.open(shard, "rt", encoding="utf-8") as f:
            for line in f:
                text = json.loads(line).get("text", "")
                if text:
                    texts.append(text)

    rng = random.Random(seed)
    rng.shuffle(texts)

    chunks = [texts[i : i + chunk_size] for i in range(0, len(texts), chunk_size)]
    workers = num_workers or max(1, min(detect_effective_cpus(), max(1, len(chunks))))

    output_bin.parent.mkdir(parents=True, exist_ok=True)
    tmp_bin = output_bin.with_suffix(output_bin.suffix + ".tmp")
    total_tokens = 0

    with open(tmp_bin, "wb") as fout:
        if workers == 1:
            for chunk in tqdm(chunks, desc="Tokenizing (GPT-2 uint16)"):
                arr = _tokenize_chunk(chunk)
                fout.write(arr.tobytes())
                total_tokens += len(arr)
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
                for arr in tqdm(
                    executor.map(_tokenize_chunk, chunks),
                    total=len(chunks),
                    desc="Tokenizing (GPT-2 uint16)",
                ):
                    fout.write(arr.tobytes())
                    total_tokens += len(arr)

    tmp_bin.replace(output_bin)

    # Sanity verification
    file_bytes = output_bin.stat().st_size
    assert file_bytes == total_tokens * 2, (
        f"Expected {total_tokens * 2} bytes for uint16, got {file_bytes}"
    )

    report = {
        "output_bin": str(output_bin),
        "num_docs": len(texts),
        "total_tokens": total_tokens,
        "file_size_mb": round(file_bytes / (1024 * 1024), 2),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    tmp_stats = stats_path.with_suffix(stats_path.suffix + ".tmp")
    tmp_stats.write_text(json.dumps(report, indent=2), encoding="utf-8")
    tmp_stats.replace(stats_path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 8 resumable global shuffle & GPT-2 tokenization.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-bin", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    report = shuffle_and_tokenize(
        input_dir=args.input_dir,
        output_bin=args.output_bin,
        seed=args.seed,
        chunk_size=args.chunk_size,
        num_workers=args.num_workers,
        resume=not args.no_resume,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
