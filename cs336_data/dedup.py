"""Exact line deduplication, MinHash + LSH fuzzy document deduplication, and decontamination."""

from __future__ import annotations

import os
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import mmh3
import numpy as np

try:
    from cs336_data import _cpp_accel as _cpp
except ImportError:
    _cpp = None


def _use_cpp() -> bool:
    return _cpp is not None and os.environ.get("CS336_DISABLE_CPP") != "1"

_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")

# Fast ASCII translation table matching normalize_text(): lowercase A-Z, keep [a-z0-9_\s], space everything else
_ASCII_NORM_TABLE = str.maketrans(
    {
        i: (
            chr(i).lower()
            if (chr(i).isalnum() or chr(i) == "_" or chr(i).isspace())
            else " "
        )
        for i in range(128)
    }
)

# Odd 64-bit golden-ratio multiplier for vectorized polynomial rolling n-gram hashing
_ROLLING_MULT = np.uint64(0x9E3779B97F4A7C15)
_WORD_HASH_CACHE: dict[str, int] = {}
_WORD_HASH_CACHE_MAX = 250_000


def _word_hash64(word: str) -> int:
    h = _WORD_HASH_CACHE.get(word)
    if h is None:
        h = mmh3.hash64(word, signed=False)[0]
        if len(_WORD_HASH_CACHE) < _WORD_HASH_CACHE_MAX:
            _WORD_HASH_CACHE[word] = h
    return h


def rolling_ngram_hashes_uint64(tokens: list[str], n: int) -> np.ndarray:
    """Compute deterministic 64-bit polynomial hashes for all word n-grams in vectorized C."""
    num_tokens = len(tokens)
    if num_tokens == 0:
        return np.empty(0, dtype=np.uint64)

    cache = _WORD_HASH_CACHE
    cache_get = cache.get
    word_hashes = np.fromiter(
        (
            h if (h := cache_get(tok)) is not None else _word_hash64(tok)
            for tok in tokens
        ),
        dtype=np.uint64,
        count=num_tokens,
    )
    eff_n = min(n, num_tokens)
    m = num_tokens - eff_n + 1
    with np.errstate(over="ignore"):
        h = word_hashes[:m].copy()
        for j in range(1, eff_n):
            h = h * _ROLLING_MULT + word_hashes[j : j + m]
    return h


def normalize_text(text: str) -> str:
    """Normalize text for fuzzy deduplication (RefinedWeb / CS336 spec).

    Applies NFD Unicode normalization, removes accents (combining marks),
    lowercases, removes punctuation, and collapses whitespace.
    """
    if text.isascii():
        return " ".join(text.translate(_ASCII_NORM_TABLE).split())
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.lower()
    text = _PUNCT_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def extract_word_ngrams(text: str, n: int) -> set[str]:
    """Extract normalized word n-grams as a set of space-joined strings."""
    tokens = normalize_text(text).split()
    if not tokens:
        return set()
    if len(tokens) < n:
        return {" ".join(tokens)}
    return {" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def exact_line_deduplication(
    input_files: list[os.PathLike],
    output_directory: os.PathLike,
) -> None:
    """Two-pass exact line deduplication using 128-bit line hashes to save memory.

    Removes any line that appears more than once across the corpus of `input_files`,
    rewriting each file with its original basename into `output_directory`.
    """
    out_dir = Path(output_directory)
    out_dir.mkdir(parents=True, exist_ok=True)

    line_counts: Counter[int] = Counter()
    for filepath in input_files:
        with open(filepath, encoding="utf-8", errors="replace") as f:
            for line in f:
                h = mmh3.hash128(line.rstrip("\r\n"), signed=False)
                line_counts[h] += 1

    for filepath in input_files:
        src = Path(filepath)
        dst = out_dir / src.name
        with (
            open(src, encoding="utf-8", errors="replace") as fin,
            open(dst, "w", encoding="utf-8") as fout,
        ):
            for line in fin:
                h = mmh3.hash128(line.rstrip("\r\n"), signed=False)
                if line_counts[h] == 1:
                    fout.write(line)


def _generate_hash_params(num_hashes: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Generate deterministic universal hash parameters (a, b) for vectorized MinHash."""
    rng = np.random.default_rng(seed)
    # Keep coefficients in uint64 safe range (< 2^31) so a * h + b fits in uint64 or object math
    a = rng.integers(1, (1 << 31) - 1, size=num_hashes, dtype=np.uint64)
    b = rng.integers(0, (1 << 31) - 1, size=num_hashes, dtype=np.uint64)
    return a, b


def compute_minhash_signature(
    ngram_set: set[str],
    num_hashes: int,
    hash_params: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Compute a uint64 MinHash signature of length `num_hashes` for an n-gram set."""
    if not ngram_set:
        return np.full(num_hashes, np.iinfo(np.uint64).max, dtype=np.uint64)

    a, b = hash_params if hash_params is not None else _generate_hash_params(num_hashes)
    # Hash each n-gram once to a 32-bit unsigned int so a*h + b never overflows uint64
    base_hashes = np.fromiter(
        (mmh3.hash(ng, seed=0, signed=False) for ng in ngram_set),
        dtype=np.uint64,
        count=len(ngram_set),
    )
    # Vectorized (num_hashes, num_ngrams) in chunks to bound peak memory
    sig = np.full(num_hashes, np.iinfo(np.uint64).max, dtype=np.uint64)
    prime = np.uint64((1 << 32) - 5)  # Largest 32-bit prime (4294967291)
    chunk_size = 4096
    for start in range(0, len(base_hashes), chunk_size):
        chunk = base_hashes[start : start + chunk_size]
        hashed = (a[:, None] * chunk[None, :] + b[:, None]) % prime
        np.minimum(sig, hashed.min(axis=1), out=sig)
    return sig


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, x: int, y: int) -> None:
        rx, ry = self.find(x), self.find(y)
        if rx != ry:
            self.parent[ry] = rx


def jaccard_similarity(set_a: set[str], set_b: set[str]) -> float:
    """Compute exact Jaccard similarity between two sets."""
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    inter = len(set_a & set_b)
    union = len(set_a) + len(set_b) - inter
    return inter / union if union else 0.0


def minhash_deduplication(
    input_files: list[os.PathLike],
    num_hashes: int,
    num_bands: int,
    ngrams: int,
    jaccard_threshold: float,
    output_directory: os.PathLike,
    seed: int = 42,
) -> None:
    """Perform fuzzy document deduplication using MinHash + LSH and exact Jaccard verification."""
    if num_hashes % num_bands != 0:
        raise ValueError(f"num_hashes ({num_hashes}) must be divisible by num_bands ({num_bands})")

    out_dir = Path(output_directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = [Path(p) for p in input_files]
    n_docs = len(files)
    if n_docs == 0:
        return

    rows_per_band = num_hashes // num_bands
    hash_params = _generate_hash_params(num_hashes, seed=seed)

    # 1. Extract n-grams and compute MinHash signatures + LSH buckets
    doc_ngrams: list[set[str]] = []
    buckets: dict[tuple[int, bytes], list[int]] = defaultdict(list)

    for idx, filepath in enumerate(files):
        text = filepath.read_text(encoding="utf-8", errors="replace")
        ng_set = extract_word_ngrams(text, ngrams)
        doc_ngrams.append(ng_set)
        sig = compute_minhash_signature(ng_set, num_hashes, hash_params=hash_params)
        for band_idx in range(num_bands):
            start = band_idx * rows_per_band
            band_bytes = sig[start : start + rows_per_band].tobytes()
            buckets[(band_idx, band_bytes)].append(idx)

    # 2. Verify candidate pairs via exact Jaccard similarity & cluster via Union-Find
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

    # 3. Randomly select one document per cluster to retain
    clusters: dict[int, list[int]] = defaultdict(list)
    for idx in range(n_docs):
        clusters[dsu.find(idx)].append(idx)

    rng = random.Random(seed)
    kept_indices = {rng.choice(members) for members in clusters.values()}

    # 4. Write retained documents with original unmodified text
    for idx in sorted(kept_indices):
        src = files[idx]
        dst = out_dir / src.name
        dst.write_bytes(src.read_bytes())


def _generate_multiply_shift_params(
    num_hashes: int, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Generate odd 64-bit multipliers and 64-bit offsets for SIMD-friendly multiply-shift MinHash."""
    rng = np.random.default_rng(seed)
    a = rng.integers(1, (1 << 63) - 1, size=num_hashes, dtype=np.uint64) | np.uint64(1)
    b = rng.integers(0, (1 << 63) - 1, size=num_hashes, dtype=np.uint64)
    return a, b


def compute_minhash_signature_from_tokens(
    tokens: list[str],
    n: int,
    num_hashes: int,
    hash_params: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Fast uint32 MinHash signature directly from normalized word tokens using multiply-shift hashing (no modulo)."""
    if not tokens:
        return np.full(num_hashes, np.iinfo(np.uint32).max, dtype=np.uint32)

    a, b = (
        hash_params
        if hash_params is not None
        else _generate_multiply_shift_params(num_hashes)
    )
    ng64 = rolling_ngram_hashes_uint64(tokens, n)
    base_hashes = np.unique(ng64)
    sig = np.full(num_hashes, np.iinfo(np.uint32).max, dtype=np.uint32)
    shift = np.uint64(32)
    chunk_size = 2048
    with np.errstate(over="ignore"):
        for start in range(0, len(base_hashes), chunk_size):
            chunk = base_hashes[start : start + chunk_size]
            # Dietzfelbinger multiply-shift: ((a * x + b) mod 2^64) >> 32 (pure AVX/SIMD, ~20x faster than % prime)
            hashed = ((a[:, None] * chunk[None, :] + b[:, None]) >> shift).astype(np.uint32)
            np.minimum(sig, hashed.min(axis=1), out=sig)
    return sig


def compute_minhash_signature_from_text(
    text: str,
    n: int,
    num_hashes: int,
    hash_params: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Fast uint32 MinHash signature directly from raw text (C++17 accelerated when available)."""
    a, b = (
        hash_params
        if hash_params is not None
        else _generate_multiply_shift_params(num_hashes)
    )
    if _use_cpp():
        raw = _cpp.minhash_from_text(text, n, a, b)
        return np.frombuffer(raw, dtype=np.uint32).copy()
    tokens = normalize_text(text).split()
    return compute_minhash_signature_from_tokens(tokens, n, num_hashes, hash_params=(a, b))


def build_validation_ngram_hashes(
    valid_bin_path: str | Path,
    n: int = 13,
    eos_token_id: int = 50256,
) -> set[int]:
    """Decode a GPT-2 uint16 validation .bin file and return 64-bit rolling hashes of all n-grams."""
    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    tokens = np.fromfile(valid_bin_path, dtype=np.uint16)
    eos_positions = np.flatnonzero(tokens == eos_token_id)
    use_cpp = _use_cpp()

    ngram_hashes: set[int] = set()
    start = 0
    for end in eos_positions:
        if end > start:
            doc_text = enc.decode(tokens[start:end].tolist())
            if use_cpp:
                raw = _cpp.rolling_ngram_hashes_bytes(doc_text, n)
                if len(raw) >= 8:
                    ngram_hashes.update(np.frombuffer(raw, dtype=np.uint64).tolist())
            else:
                doc_words = normalize_text(doc_text).split()
                if len(doc_words) >= n:
                    ngram_hashes.update(rolling_ngram_hashes_uint64(doc_words, n).tolist())
        start = int(end) + 1
    if start < len(tokens):
        doc_text = enc.decode(tokens[start:].tolist())
        if use_cpp:
            raw = _cpp.rolling_ngram_hashes_bytes(doc_text, n)
            if len(raw) >= 8:
                ngram_hashes.update(np.frombuffer(raw, dtype=np.uint64).tolist())
        else:
            doc_words = normalize_text(doc_text).split()
            if len(doc_words) >= n:
                ngram_hashes.update(rolling_ngram_hashes_uint64(doc_words, n).tolist())

    return ngram_hashes


def is_contaminated(
    text: str,
    val_ngram_hashes: set[int],
    n: int = 13,
    *,
    normalized_tokens: list[str] | None = None,
) -> bool:
    """Return True if `text` shares at least one normalized n-gram with the validation set."""
    if not val_ngram_hashes:
        return False
    if normalized_tokens is None and _use_cpp():
        raw = _cpp.rolling_ngram_hashes_bytes(text, n)
        if not raw:
            return False
        return not val_ngram_hashes.isdisjoint(np.frombuffer(raw, dtype=np.uint64).tolist())
    tokens = normalized_tokens if normalized_tokens is not None else normalize_text(text).split()
    if len(tokens) < n:
        return False
    hashes = rolling_ngram_hashes_uint64(tokens, n)
    return not val_ngram_hashes.isdisjoint(hashes.tolist())
