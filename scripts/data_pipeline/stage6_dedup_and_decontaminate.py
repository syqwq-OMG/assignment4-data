"""Stage 6: Streaming, memory-bounded exact dedup, line dedup, MinHash+LSH fuzzy dedup, and decontamination."""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import gzip
import json
import os
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

import mmh3
import numpy as np
from tqdm import tqdm

from cs336_data.dedup import (
    _UnionFind,
    _generate_hash_params,
    build_validation_ngram_hashes,
    compute_minhash_signature_from_tokens,
    is_contaminated,
    normalize_text,
)
from scripts.data_pipeline.stage1_to_5_filter_wets import detect_effective_cpus

try:
    from isal import igzip as _gz_mod
except ImportError:
    _gz_mod = gzip


def _open_gz_rt(path: Path):
    return _gz_mod.open(path, "rt", encoding="utf-8")


def _open_gz_wt(path: Path, compresslevel: int = 2):
    return _gz_mod.open(path, "wt", encoding="utf-8", compresslevel=compresslevel)


def _compute_shard_signatures(
    args_tuple: tuple[Path, int, int, int],
) -> tuple[Path, np.ndarray, np.ndarray, np.ndarray]:
    """Worker: compute uint32 MinHash signatures and lightweight metadata for one shard."""
    shard_path, minhash_ngrams, num_hashes, seed = args_tuple
    hash_params = _generate_hash_params(num_hashes, seed=seed)
    sigs: list[np.ndarray] = []
    q_scores: list[float] = []
    text_lens: list[int] = []

    with _open_gz_rt(shard_path) as f:
        for line in f:
            doc = json.loads(line)
            text = doc["text"]
            tokens = normalize_text(text).split()
            sigs.append(
                compute_minhash_signature_from_tokens(
                    tokens, minhash_ngrams, num_hashes, hash_params=hash_params
                )
            )
            q_scores.append(float(doc.get("quality_score", 0.0)))
            text_lens.append(len(text))

    if sigs:
        sig_mat = np.vstack(sigs).astype(np.uint32, copy=False)
    else:
        sig_mat = np.empty((0, num_hashes), dtype=np.uint32)
    return (
        shard_path,
        sig_mat,
        np.asarray(q_scores, dtype=np.float32),
        np.asarray(text_lens, dtype=np.int32),
    )


def run_dedup_and_decontamination(
    input_dir: Path,
    output_dir: Path,
    valid_bin: Path | None = None,
    *,
    max_line_freq: int = 3,
    min_words_after_line_dedup: int = 50,
    num_hashes: int = 128,
    num_bands: int = 16,
    minhash_ngrams: int = 5,
    jaccard_threshold: float = 0.80,
    decontam_ngrams: int = 13,
    max_bucket_size: int = 200,
    num_workers: int | None = None,
    seed: int = 42,
) -> dict:
    """Run memory-bounded Stage 6 deduplication and validation decontamination on .jsonl.gz shards."""
    if num_hashes % num_bands != 0:
        raise ValueError(f"num_hashes ({num_hashes}) must be divisible by num_bands ({num_bands})")

    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    shards = sorted(input_dir.glob("*.jsonl.gz"))
    if not shards:
        raise FileNotFoundError(f"No .jsonl.gz shards found in {input_dir}")

    tmp_dir = output_dir / "_tmp_stage6"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    p1_dir = tmp_dir / "pass1"
    p2_dir = tmp_dir / "pass2"
    p1_dir.mkdir(parents=True, exist_ok=True)
    p2_dir.mkdir(parents=True, exist_ok=True)

    stats: Counter[str] = Counter()

    try:
        # Optional validation decontamination index
        val_ngram_hashes: set[int] = set()
        if valid_bin is not None:
            val_ngram_hashes = build_validation_ngram_hashes(valid_bin, n=decontam_ngrams)
            stats["validation_ngrams_indexed"] = len(val_ngram_hashes)

        # Pass 1: Streaming exact URL/doc dedup + fast rolling-hash decontamination + line hash counts
        seen_urls: set[int] = set()
        seen_docs: set[int] = set()
        line_counts: dict[int, int] = {}
        line_cap = max_line_freq + 1
        p1_shards: list[Path] = []
        p1_shard_limit = 50_000
        p1_count_in_shard = 0
        p1_out = None

        def _rotate_p1_shard():
            nonlocal p1_out, p1_count_in_shard
            if p1_out is not None:
                p1_out.close()
            shard_path = p1_dir / f"p1_{len(p1_shards):05d}.jsonl.gz"
            p1_shards.append(shard_path)
            p1_out = _open_gz_wt(shard_path, compresslevel=1)
            p1_count_in_shard = 0

        for shard in tqdm(shards, desc="Stage 6 Pass 1 (Exact dedup + Decontam + Line count)"):
            with _open_gz_rt(shard) as f:
                for raw_line in f:
                    stats["input_docs"] += 1
                    doc = json.loads(raw_line)
                    url = doc.get("url", "")
                    text = doc.get("text", "")

                    if url:
                        url_h = mmh3.hash64(url, signed=False)[0]
                        if url_h in seen_urls:
                            stats["drop_exact_url_dup"] += 1
                            continue
                        seen_urls.add(url_h)

                    norm = normalize_text(text)
                    doc_h = mmh3.hash64(norm, signed=False)[0]
                    if doc_h in seen_docs:
                        stats["drop_exact_doc_dup"] += 1
                        continue
                    seen_docs.add(doc_h)

                    if val_ngram_hashes and is_contaminated(
                        text,
                        val_ngram_hashes,
                        n=decontam_ngrams,
                        normalized_tokens=norm.split(),
                    ):
                        stats["drop_validation_contaminated"] += 1
                        continue

                    for line in text.splitlines():
                        lh = mmh3.hash64(line.strip(), signed=False)[0]
                        c = line_counts.get(lh, 0)
                        if c < line_cap:
                            line_counts[lh] = c + 1

                    if p1_out is None or p1_count_in_shard >= p1_shard_limit:
                        _rotate_p1_shard()
                    p1_out.write(raw_line if raw_line.endswith("\n") else raw_line + "\n")
                    p1_count_in_shard += 1

        if p1_out is not None:
            p1_out.close()

        # Free Pass 1 hash sets before Pass 2
        del seen_urls, seen_docs, val_ngram_hashes
        gc.collect()

        # Pass 2: Streaming exact line deduplication -> write Pass 2 shards
        p2_shards: list[Path] = []
        p2_shard_limit = 50_000
        p2_count_in_shard = 0
        p2_out = None
        n_docs = 0

        def _rotate_p2_shard():
            nonlocal p2_out, p2_count_in_shard
            if p2_out is not None:
                p2_out.close()
            shard_path = p2_dir / f"p2_{len(p2_shards):05d}.jsonl.gz"
            p2_shards.append(shard_path)
            p2_out = _open_gz_wt(shard_path, compresslevel=1)
            p2_count_in_shard = 0

        for shard in tqdm(p1_shards, desc="Stage 6 Pass 2 (Exact line dedup)"):
            with _open_gz_rt(shard) as f:
                for raw_line in f:
                    doc = json.loads(raw_line)
                    kept_lines = [
                        line
                        for line in doc["text"].splitlines()
                        if line_counts.get(mmh3.hash64(line.strip(), signed=False)[0], 0) <= max_line_freq
                    ]
                    new_text = "\n".join(kept_lines).strip()
                    if len(new_text.split()) < min_words_after_line_dedup:
                        stats["drop_short_after_line_dedup"] += 1
                        continue
                    doc["text"] = new_text
                    if p2_out is None or p2_count_in_shard >= p2_shard_limit:
                        _rotate_p2_shard()
                    p2_out.write(json.dumps(doc, ensure_ascii=False) + "\n")
                    p2_count_in_shard += 1
                    n_docs += 1
            shard.unlink(missing_ok=True)

        if p2_out is not None:
            p2_out.close()

        # Free line_counts before MinHash signatures
        del line_counts
        gc.collect()

        # Pass 3a: Parallel MinHash signature computation (uint32, 512 bytes/doc for 128 hashes)
        workers = num_workers or max(1, min(detect_effective_cpus(), max(1, len(p2_shards))))
        sig_jobs = [(shard, minhash_ngrams, num_hashes, seed) for shard in p2_shards]
        shard_results: dict[Path, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

        if workers == 1 or len(sig_jobs) <= 1:
            for job in tqdm(sig_jobs, desc="Stage 6 Pass 3a (MinHash signatures)"):
                sp, sm, qs, tl = _compute_shard_signatures(job)
                shard_results[sp] = (sm, qs, tl)
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
                futures = [executor.submit(_compute_shard_signatures, job) for job in sig_jobs]
                for fut in tqdm(
                    concurrent.futures.as_completed(futures),
                    total=len(futures),
                    desc="Stage 6 Pass 3a (MinHash signatures)",
                ):
                    sp, sm, qs, tl = fut.result()
                    shard_results[sp] = (sm, qs, tl)

        if n_docs > 0:
            sigs = np.vstack([shard_results[sp][0] for sp in p2_shards])
            quality_scores = np.concatenate([shard_results[sp][1] for sp in p2_shards])
            text_lens = np.concatenate([shard_results[sp][2] for sp in p2_shards])
        else:
            sigs = np.empty((0, num_hashes), dtype=np.uint32)
            quality_scores = np.empty(0, dtype=np.float32)
            text_lens = np.empty(0, dtype=np.int32)
        del shard_results
        gc.collect()

        # Pass 3b: Band-by-band LSH + signature Jaccard verification (only 1 band in RAM at a time)
        rows_per_band = num_hashes // num_bands
        dsu = _UnionFind(n_docs)
        min_matches = int(np.ceil(jaccard_threshold * num_hashes))

        for band_idx in tqdm(range(num_bands), desc="Stage 6 Pass 3b (Band-by-band LSH)"):
            start = band_idx * rows_per_band
            band_view = np.ascontiguousarray(sigs[:, start : start + rows_per_band])
            buckets: dict[bytes, list[int]] = defaultdict(list)
            for idx in range(n_docs):
                buckets[band_view[idx].tobytes()].append(idx)

            for doc_ids in buckets.values():
                k = len(doc_ids)
                if k < 2:
                    continue
                if k > max_bucket_size:
                    # Star comparison against first item to prevent O(k^2) blowup on template spam
                    anchor = doc_ids[0]
                    anchor_sig = sigs[anchor]
                    for j in doc_ids[1:]:
                        if dsu.find(anchor) != dsu.find(j):
                            if int(np.count_nonzero(anchor_sig == sigs[j])) >= min_matches:
                                dsu.union(anchor, j)
                    continue

                for i_pos in range(k):
                    i = doc_ids[i_pos]
                    sig_i = sigs[i]
                    for j_pos in range(i_pos + 1, k):
                        j = doc_ids[j_pos]
                        if dsu.find(i) == dsu.find(j):
                            continue
                        if int(np.count_nonzero(sig_i == sigs[j])) >= min_matches:
                            dsu.union(i, j)

            del buckets

        del sigs
        gc.collect()

        # Retain the highest quality_score (tie-break: longest) document from each cluster
        best_in_cluster: dict[int, int] = {}
        for idx in range(n_docs):
            root = dsu.find(idx)
            prev = best_in_cluster.get(root)
            if prev is None:
                best_in_cluster[root] = idx
            else:
                if (quality_scores[idx], text_lens[idx]) > (
                    quality_scores[prev],
                    text_lens[prev],
                ):
                    best_in_cluster[root] = idx

        kept_mask = np.zeros(n_docs, dtype=bool)
        for best_idx in best_in_cluster.values():
            kept_mask[best_idx] = True

        kept_count = int(kept_mask.sum())
        stats["drop_minhash_fuzzy_dup"] = n_docs - kept_count
        del best_in_cluster, dsu, quality_scores, text_lens
        gc.collect()

        # Pass 4: Stream Pass 2 shards -> write final deduplicated shards (50k docs/shard)
        out_shard_size = 50_000
        out_shard_idx = 0
        out_count = 0
        out_f = None
        global_idx = 0

        for shard in tqdm(p2_shards, desc="Stage 6 Pass 4 (Writing deduplicated shards)"):
            with _open_gz_rt(shard) as f:
                for raw_line in f:
                    if kept_mask[global_idx]:
                        if out_f is None or out_count >= out_shard_size:
                            if out_f is not None:
                                out_f.close()
                            out_path = output_dir / f"dedup_{out_shard_idx:04d}.jsonl.gz"
                            out_f = _open_gz_wt(out_path, compresslevel=2)
                            out_shard_idx += 1
                            out_count = 0
                        out_f.write(raw_line if raw_line.endswith("\n") else raw_line + "\n")
                        out_count += 1
                    global_idx += 1
            shard.unlink(missing_ok=True)

        if out_f is not None:
            out_f.close()

        stats["kept_docs"] = kept_count
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)

    elapsed = time.perf_counter() - t0
    report = {
        "elapsed_seconds": round(elapsed, 2),
        "counts": dict(stats),
    }
    (output_dir / "dedup_stats.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 6 deduplication and validation decontamination.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--valid-bin", type=Path, default=None)
    parser.add_argument("--max-line-freq", type=int, default=3)
    parser.add_argument("--num-hashes", type=int, default=128)
    parser.add_argument("--num-bands", type=int, default=16)
    parser.add_argument("--minhash-ngrams", type=int, default=5)
    parser.add_argument("--jaccard-threshold", type=float, default=0.80)
    parser.add_argument("--decontam-ngrams", type=int, default=13)
    parser.add_argument("--max-bucket-size", type=int, default=200)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    report = run_dedup_and_decontamination(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        valid_bin=args.valid_bin,
        max_line_freq=args.max_line_freq,
        num_hashes=args.num_hashes,
        num_bands=args.num_bands,
        minhash_ngrams=args.minhash_ngrams,
        jaccard_threshold=args.jaccard_threshold,
        decontam_ngrams=args.decontam_ngrams,
        max_bucket_size=args.max_bucket_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
