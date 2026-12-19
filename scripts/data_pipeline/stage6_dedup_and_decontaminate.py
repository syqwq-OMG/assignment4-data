"""Stage 6: Resumable, streaming, memory-bounded dedup (exact + line + MinHash-LSH) & decontamination."""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import gzip
import json
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

import mmh3
import numpy as np
from tqdm import tqdm

from cs336_data.common import detect_effective_cpus
from cs336_data.dedup import (
    _UnionFind,
    _generate_multiply_shift_params,
    build_validation_ngram_hashes,
    compute_minhash_signature_from_tokens,
    is_contaminated,
    normalize_text,
)

try:
    from isal import igzip as _gz_mod
except ImportError:
    _gz_mod = gzip


def _open_gz_rt(path: Path):
    return _gz_mod.open(path, "rt", encoding="utf-8")


def _open_gz_wt(path: Path, compresslevel: int = 2):
    return _gz_mod.open(path, "wt", encoding="utf-8", compresslevel=compresslevel)


def _atomic_write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def _atomic_savez(path: Path, **arrays: np.ndarray) -> None:
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def _atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, arr)
    tmp.replace(path)


def _compute_shard_signatures(
    args_tuple: tuple[Path, Path, int, int, int, bool],
) -> tuple[Path, Path]:
    """Worker: compute uint32 MinHash signatures for one shard and persist atomically as .npz."""
    shard_path, sig_path, minhash_ngrams, num_hashes, seed, resume = args_tuple
    if resume and sig_path.exists():
        return shard_path, sig_path

    hash_params = _generate_multiply_shift_params(num_hashes, seed=seed)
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

    _atomic_savez(
        sig_path,
        sigs=sig_mat,
        q_scores=np.asarray(q_scores, dtype=np.float32),
        text_lens=np.asarray(text_lens, dtype=np.int32),
    )
    return shard_path, sig_path


def _save_pass1_checkpoint(
    ckpt_dir: Path,
    processed_names: list[str],
    seen_urls: set[int],
    seen_docs: set[int],
    line_counts: dict[int, int],
    stats: Counter[str],
) -> None:
    state_npz = ckpt_dir / "pass1_state.npz"
    meta_json = ckpt_dir / "pass1_meta.json"
    _atomic_savez(
        state_npz,
        seen_urls=np.fromiter(seen_urls, dtype=np.uint64, count=len(seen_urls)),
        seen_docs=np.fromiter(seen_docs, dtype=np.uint64, count=len(seen_docs)),
        line_keys=np.fromiter(line_counts.keys(), dtype=np.uint64, count=len(line_counts)),
        line_vals=np.fromiter(line_counts.values(), dtype=np.uint8, count=len(line_counts)),
    )
    _atomic_write_json(
        meta_json,
        {
            "processed_shards": processed_names,
            "stats": dict(stats),
        },
    )


def _load_line_counts(ckpt_dir: Path) -> dict[int, int]:
    state_npz = ckpt_dir / "pass1_state.npz"
    with np.load(state_npz) as data:
        keys = data["line_keys"].tolist()
        vals = data["line_vals"].tolist()
    return dict(zip(keys, vals))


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
    resume: bool = True,
    checkpoint_every: int = 50,
    keep_checkpoints: bool = False,
    seed: int = 42,
) -> dict:
    """Run resumable, memory-bounded Stage 6 dedup and validation decontamination on .jsonl.gz shards."""
    if num_hashes % num_bands != 0:
        raise ValueError(f"num_hashes ({num_hashes}) must be divisible by num_bands ({num_bands})")

    stats_path = output_dir / "dedup_stats.json"
    if resume and stats_path.exists():
        try:
            cached = json.loads(stats_path.read_text(encoding="utf-8"))
            if list(output_dir.glob("dedup_*.jsonl.gz")) or cached.get("counts", {}).get("kept_docs") == 0:
                return cached
        except (OSError, json.JSONDecodeError):
            pass

    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    shards = sorted(input_dir.glob("*.jsonl.gz"))
    if not shards:
        raise FileNotFoundError(f"No .jsonl.gz shards found in {input_dir}")

    ckpt_dir = output_dir / "_ckpt_stage6"
    if not resume and ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    p1_dir = ckpt_dir / "pass1"
    p2_dir = ckpt_dir / "pass2"
    sig_dir = ckpt_dir / "sigs"
    p1_dir.mkdir(parents=True, exist_ok=True)
    p2_dir.mkdir(parents=True, exist_ok=True)
    sig_dir.mkdir(parents=True, exist_ok=True)

    p1_done_path = ckpt_dir / "pass1_done.json"
    p2_done_path = ckpt_dir / "pass2_done.json"
    lsh_done_path = ckpt_dir / "lsh_done.json"
    kept_mask_path = ckpt_dir / "kept_mask.npy"

    stats: Counter[str] = Counter()
    line_counts: dict[int, int] | None = None

    # --- Pass 1: Streaming exact URL/doc dedup + fast rolling-hash decontamination + line counts ---
    p1_shards = [p1_dir / f"p1_{idx:05d}.jsonl.gz" for idx in range(len(shards))]

    if resume and p1_done_path.exists():
        p1_done = json.loads(p1_done_path.read_text(encoding="utf-8"))
        stats.update(p1_done["stats"])
    else:
        seen_urls: set[int] = set()
        seen_docs: set[int] = set()
        line_counts = {}
        processed_set: set[str] = set()
        processed_names: list[str] = []

        meta_json = ckpt_dir / "pass1_meta.json"
        state_npz = ckpt_dir / "pass1_state.npz"
        if resume and meta_json.exists() and state_npz.exists():
            meta = json.loads(meta_json.read_text(encoding="utf-8"))
            processed_names = list(meta["processed_shards"])
            processed_set = set(processed_names)
            stats.update(meta["stats"])
            with np.load(state_npz) as data:
                seen_urls = set(data["seen_urls"].tolist())
                seen_docs = set(data["seen_docs"].tolist())
                line_counts = dict(zip(data["line_keys"].tolist(), data["line_vals"].tolist()))

        # Build validation decontamination index only if there are remaining Pass 1 shards
        remaining_indices = [
            idx for idx, s in enumerate(shards) if s.name not in processed_set
        ]
        val_ngram_hashes: set[int] = set()
        if valid_bin is not None and remaining_indices:
            val_ngram_hashes = build_validation_ngram_hashes(valid_bin, n=decontam_ngrams)
            stats["validation_ngrams_indexed"] = len(val_ngram_hashes)

        line_cap = min(255, max_line_freq + 1)
        shards_since_ckpt = 0

        for idx in tqdm(
            remaining_indices,
            initial=len(shards) - len(remaining_indices),
            total=len(shards),
            desc="Stage 6 Pass 1 (Exact dedup + Decontam + Line count)",
        ):
            shard = shards[idx]
            p1_out_path = p1_shards[idx]
            p1_tmp = p1_out_path.with_suffix(p1_out_path.suffix + ".tmp")

            with _open_gz_rt(shard) as fin, _open_gz_wt(p1_tmp, compresslevel=1) as fout:
                for raw_line in fin:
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

                    fout.write(raw_line if raw_line.endswith("\n") else raw_line + "\n")

            p1_tmp.replace(p1_out_path)
            processed_names.append(shard.name)
            shards_since_ckpt += 1
            if checkpoint_every > 0 and shards_since_ckpt >= checkpoint_every:
                _save_pass1_checkpoint(
                    ckpt_dir, processed_names, seen_urls, seen_docs, line_counts, stats
                )
                shards_since_ckpt = 0

        # Final Pass 1 checkpoint
        _save_pass1_checkpoint(
            ckpt_dir, processed_names, seen_urls, seen_docs, line_counts, stats
        )
        _atomic_write_json(p1_done_path, {"stats": dict(stats)})
        del seen_urls, seen_docs, val_ngram_hashes
        gc.collect()

    # --- Pass 2: Per-shard resumable exact line deduplication ---
    p2_shards = [p2_dir / f"p2_{idx:05d}.jsonl.gz" for idx in range(len(shards))]

    if resume and p2_done_path.exists():
        p2_done = json.loads(p2_done_path.read_text(encoding="utf-8"))
        stats["drop_short_after_line_dedup"] = p2_done["drop_short_after_line_dedup"]
        n_docs = p2_done["n_docs"]
    else:
        if line_counts is None:
            line_counts = _load_line_counts(ckpt_dir)

        n_docs = 0
        total_dropped_short = 0

        for idx, p1_shard in enumerate(tqdm(p1_shards, desc="Stage 6 Pass 2 (Exact line dedup)")):
            p2_shard = p2_shards[idx]
            p2_meta = p2_shard.with_suffix(".meta.json")
            if resume and p2_shard.exists() and p2_meta.exists():
                m = json.loads(p2_meta.read_text(encoding="utf-8"))
                n_docs += m["kept"]
                total_dropped_short += m["dropped_short"]
                continue

            p2_tmp = p2_shard.with_suffix(p2_shard.suffix + ".tmp")
            shard_kept = 0
            shard_dropped_short = 0
            with _open_gz_rt(p1_shard) as fin, _open_gz_wt(p2_tmp, compresslevel=1) as fout:
                for raw_line in fin:
                    doc = json.loads(raw_line)
                    kept_lines = [
                        line
                        for line in doc["text"].splitlines()
                        if line_counts.get(mmh3.hash64(line.strip(), signed=False)[0], 0)
                        <= max_line_freq
                    ]
                    new_text = "\n".join(kept_lines).strip()
                    if len(new_text.split()) < min_words_after_line_dedup:
                        shard_dropped_short += 1
                        continue
                    doc["text"] = new_text
                    fout.write(json.dumps(doc, ensure_ascii=False) + "\n")
                    shard_kept += 1

            p2_tmp.replace(p2_shard)
            _atomic_write_json(p2_meta, {"kept": shard_kept, "dropped_short": shard_dropped_short})
            n_docs += shard_kept
            total_dropped_short += shard_dropped_short

        stats["drop_short_after_line_dedup"] = total_dropped_short
        _atomic_write_json(
            p2_done_path,
            {"n_docs": n_docs, "drop_short_after_line_dedup": total_dropped_short},
        )
        # Reclaim Pass 1 temporary files & line_counts RAM now that Pass 2 is checkpointed
        del line_counts
        line_counts = None
        if not keep_checkpoints:
            shutil.rmtree(p1_dir, ignore_errors=True)
            (ckpt_dir / "pass1_state.npz").unlink(missing_ok=True)
        gc.collect()

    # --- Pass 3: Per-shard resumable MinHash signatures + Band-by-band LSH ---
    if resume and lsh_done_path.exists() and kept_mask_path.exists():
        lsh_done = json.loads(lsh_done_path.read_text(encoding="utf-8"))
        stats["drop_minhash_fuzzy_dup"] = lsh_done["drop_minhash_fuzzy_dup"]
        kept_count = lsh_done["kept_docs"]
        kept_mask = np.load(kept_mask_path)
    else:
        sig_paths = [sig_dir / f"sig_{idx:05d}.npz" for idx in range(len(p2_shards))]
        sig_jobs = [
            (p2_shards[idx], sig_paths[idx], minhash_ngrams, num_hashes, seed, resume)
            for idx in range(len(p2_shards))
        ]
        pending_jobs = [j for j in sig_jobs if not (resume and j[1].exists())]
        workers = num_workers or max(1, min(detect_effective_cpus(), max(1, len(pending_jobs))))

        if pending_jobs:
            if workers == 1 or len(pending_jobs) <= 1:
                for job in tqdm(
                    pending_jobs,
                    initial=len(sig_jobs) - len(pending_jobs),
                    total=len(sig_jobs),
                    desc="Stage 6 Pass 3a (MinHash signatures)",
                ):
                    _compute_shard_signatures(job)
            else:
                with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
                    futures = [executor.submit(_compute_shard_signatures, job) for job in pending_jobs]
                    for fut in tqdm(
                        concurrent.futures.as_completed(futures),
                        initial=len(sig_jobs) - len(pending_jobs),
                        total=len(sig_jobs),
                        desc="Stage 6 Pass 3a (MinHash signatures)",
                    ):
                        fut.result()

        # Assemble compact signature matrix (N x num_hashes uint32)
        if n_docs > 0:
            sig_list: list[np.ndarray] = []
            q_list: list[np.ndarray] = []
            len_list: list[np.ndarray] = []
            for sp in sig_paths:
                with np.load(sp) as data:
                    sig_list.append(data["sigs"])
                    q_list.append(data["q_scores"])
                    len_list.append(data["text_lens"])
            sigs = np.vstack(sig_list)
            quality_scores = np.concatenate(q_list)
            text_lens = np.concatenate(len_list)
            del sig_list, q_list, len_list
        else:
            sigs = np.empty((0, num_hashes), dtype=np.uint32)
            quality_scores = np.empty(0, dtype=np.float32)
            text_lens = np.empty(0, dtype=np.int32)

        # Pass 3b: Band-by-band LSH + signature Jaccard verification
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

        # Retain highest quality_score (tie-break: longest) doc per cluster
        best_in_cluster: dict[int, int] = {}
        for idx in range(n_docs):
            root = dsu.find(idx)
            prev = best_in_cluster.get(root)
            if prev is None or (quality_scores[idx], text_lens[idx]) > (
                quality_scores[prev],
                text_lens[prev],
            ):
                best_in_cluster[root] = idx

        kept_mask = np.zeros(n_docs, dtype=bool)
        for best_idx in best_in_cluster.values():
            kept_mask[best_idx] = True

        kept_count = int(kept_mask.sum())
        drop_fuzzy = n_docs - kept_count
        stats["drop_minhash_fuzzy_dup"] = drop_fuzzy
        _atomic_save_npy(kept_mask_path, kept_mask)
        _atomic_write_json(
            lsh_done_path,
            {"drop_minhash_fuzzy_dup": drop_fuzzy, "kept_docs": kept_count},
        )
        del best_in_cluster, dsu, quality_scores, text_lens
        gc.collect()

    # --- Pass 4: Stream Pass 2 shards -> write final deduplicated shards atomically ---
    out_shard_size = 50_000
    out_shard_idx = 0
    out_count = 0
    out_f = None
    out_tmp_path: Path | None = None
    out_final_path: Path | None = None
    global_idx = 0

    # Clean up any partial final shards from an interrupted Pass 4
    for old in output_dir.glob("dedup_*.jsonl.gz*"):
        old.unlink(missing_ok=True)

    for shard in tqdm(p2_shards, desc="Stage 6 Pass 4 (Writing deduplicated shards)"):
        with _open_gz_rt(shard) as f:
            for raw_line in f:
                if kept_mask[global_idx]:
                    if out_f is None or out_count >= out_shard_size:
                        if out_f is not None and out_tmp_path is not None and out_final_path is not None:
                            out_f.close()
                            out_tmp_path.replace(out_final_path)
                        out_final_path = output_dir / f"dedup_{out_shard_idx:04d}.jsonl.gz"
                        out_tmp_path = out_final_path.with_suffix(out_final_path.suffix + ".tmp")
                        out_f = _open_gz_wt(out_tmp_path, compresslevel=2)
                        out_shard_idx += 1
                        out_count = 0
                    out_f.write(raw_line if raw_line.endswith("\n") else raw_line + "\n")
                    out_count += 1
                global_idx += 1

    if out_f is not None and out_tmp_path is not None and out_final_path is not None:
        out_f.close()
        out_tmp_path.replace(out_final_path)

    stats["kept_docs"] = kept_count
    elapsed = time.perf_counter() - t0
    report = {
        "elapsed_seconds": round(elapsed, 2),
        "counts": dict(stats),
    }
    _atomic_write_json(stats_path, report)

    if not keep_checkpoints and ckpt_dir.exists():
        shutil.rmtree(ckpt_dir, ignore_errors=True)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 6 resumable deduplication & decontamination.")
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
    parser.add_argument("--checkpoint-every", type=int, default=50)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--keep-checkpoints", action="store_true")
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
        resume=not args.no_resume,
        checkpoint_every=args.checkpoint_every,
        keep_checkpoints=args.keep_checkpoints,
        seed=args.seed,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
