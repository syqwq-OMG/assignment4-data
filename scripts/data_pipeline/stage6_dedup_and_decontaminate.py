"""Stage 6: Exact URL/doc dedup, exact line dedup, MinHash+LSH fuzzy dedup, and decontamination."""

from __future__ import annotations

import argparse
import gzip
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import mmh3
from tqdm import tqdm

from cs336_data.dedup import (
    _UnionFind,
    _generate_hash_params,
    build_validation_ngram_hashes,
    compute_minhash_signature,
    extract_word_ngrams,
    is_contaminated,
    jaccard_similarity,
    normalize_text,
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
    seed: int = 42,
) -> dict:
    """Run Stage 6 deduplication and validation decontamination on Stage 1-5 .jsonl.gz shards."""
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    shards = sorted(input_dir.glob("*.jsonl.gz"))
    if not shards:
        raise FileNotFoundError(f"No .jsonl.gz shards found in {input_dir}")

    stats: Counter[str] = Counter()

    # Optional validation decontamination index
    val_ngram_hashes: set[int] = set()
    if valid_bin is not None:
        val_ngram_hashes = build_validation_ngram_hashes(valid_bin, n=decontam_ngrams)
        stats["validation_ngrams_indexed"] = len(val_ngram_hashes)

    # Pass 1: Exact URL & doc hash dedup + validation decontamination + count line hashes
    seen_urls: set[int] = set()
    seen_docs: set[int] = set()
    line_counts: Counter[int] = Counter()
    pass1_docs: list[dict] = []

    for shard in tqdm(shards, desc="Stage 6 Pass 1 (Exact dedup + Decontam + Line count)"):
        with gzip.open(shard, "rt", encoding="utf-8") as f:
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

                doc_h = mmh3.hash64(normalize_text(text), signed=False)[0]
                if doc_h in seen_docs:
                    stats["drop_exact_doc_dup"] += 1
                    continue
                seen_docs.add(doc_h)

                if val_ngram_hashes and is_contaminated(text, val_ngram_hashes, n=decontam_ngrams):
                    stats["drop_validation_contaminated"] += 1
                    continue

                for line in text.splitlines():
                    lh = mmh3.hash64(line.strip(), signed=False)[0]
                    if line_counts[lh] <= max_line_freq:
                        line_counts[lh] += 1

                pass1_docs.append(doc)

    # Pass 2: Apply exact line deduplication
    pass2_docs: list[dict] = []
    for doc in tqdm(pass1_docs, desc="Stage 6 Pass 2 (Exact line dedup)"):
        kept_lines = [
            line
            for line in doc["text"].splitlines()
            if line_counts[mmh3.hash64(line.strip(), signed=False)[0]] <= max_line_freq
        ]
        new_text = "\n".join(kept_lines).strip()
        if len(new_text.split()) < min_words_after_line_dedup:
            stats["drop_short_after_line_dedup"] += 1
            continue
        doc["text"] = new_text
        pass2_docs.append(doc)

    # Pass 3: MinHash + LSH fuzzy document deduplication
    n_docs = len(pass2_docs)
    rows_per_band = num_hashes // num_bands
    hash_params = _generate_hash_params(num_hashes, seed=seed)

    doc_ngrams: list[set[str]] = []
    buckets: dict[tuple[int, bytes], list[int]] = defaultdict(list)

    for idx, doc in enumerate(tqdm(pass2_docs, desc="Stage 6 Pass 3 (MinHash+LSH)")):
        ng_set = extract_word_ngrams(doc["text"], minhash_ngrams)
        doc_ngrams.append(ng_set)
        sig = compute_minhash_signature(ng_set, num_hashes, hash_params=hash_params)
        for band_idx in range(num_bands):
            start = band_idx * rows_per_band
            band_key = (band_idx, sig[start : start + rows_per_band].tobytes())
            buckets[band_key].append(idx)

    dsu = _UnionFind(n_docs)
    checked_pairs: set[tuple[int, int]] = set()
    for doc_ids in buckets.values():
        if len(doc_ids) < 2:
            continue
        for i_pos in range(len(doc_ids)):
            i = doc_ids[i_pos]
            for j_pos in range(i_pos + 1, len(doc_ids)):
                j = doc_ids[j_pos]
                pair = (i, j) if i < j else (j, i)
                if pair in checked_pairs:
                    continue
                checked_pairs.add(pair)
                if jaccard_similarity(doc_ngrams[i], doc_ngrams[j]) >= jaccard_threshold:
                    dsu.union(i, j)

    clusters: dict[int, list[int]] = defaultdict(list)
    for idx in range(n_docs):
        clusters[dsu.find(idx)].append(idx)

    # Retain the longest (or highest quality_score if present) document from each cluster
    kept_indices: list[int] = []
    for members in clusters.values():
        best = max(
            members,
            key=lambda i: (pass2_docs[i].get("quality_score", 0.0), len(pass2_docs[i]["text"])),
        )
        kept_indices.append(best)
    stats["drop_minhash_fuzzy_dup"] = n_docs - len(kept_indices)

    # Write output in clean shards (50k docs per shard)
    shard_size = 50_000
    kept_indices.sort()
    for shard_idx, start in enumerate(range(0, len(kept_indices), shard_size)):
        out_shard = output_dir / f"dedup_{shard_idx:04d}.jsonl.gz"
        with gzip.open(out_shard, "wt", encoding="utf-8", compresslevel=3) as out_f:
            for idx in kept_indices[start : start + shard_size]:
                out_f.write(json.dumps(pass2_docs[idx], ensure_ascii=False) + "\n")

    stats["kept_docs"] = len(kept_indices)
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
        seed=args.seed,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
