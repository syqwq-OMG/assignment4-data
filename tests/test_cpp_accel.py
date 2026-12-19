"""Equivalence and regression tests for the C++17 acceleration module (`cs336_data._cpp_accel`)."""

from __future__ import annotations

import gzip
import io
import json
import os
from pathlib import Path

import numpy as np
import pytest

from cs336_data import dedup, quality

try:
    from cs336_data import _cpp_accel as cpp
except ImportError:
    cpp = None

pytestmark = pytest.mark.skipif(cpp is None, reason="C++17 extension _cpp_accel not built")

FIXTURES = Path(__file__).parent / "fixtures"


def test_clean_c4_and_quality_match_python() -> None:
    samples = [
        (FIXTURES / "moby_extracted.txt").read_text(encoding="utf-8"),
        (FIXTURES / "high_quality_wiki_reference.txt").read_text(encoding="utf-8"),
        (FIXTURES / "low_quality_cc.txt").read_text(encoding="utf-8"),
        (
            "Short menu\n"
            "This is a real sentence with enough words.\n"
            "Accept cookies please.\n"
            "var x = {a: 1};\n"
            "Another good sentence ending with quote.”\n"
            "\u00a0Indented\u00a0words\u00a0ending\u00a0with\u00a0period.\n"
        ),
    ]

    prev = os.environ.get("CS336_DISABLE_CPP")
    try:
        for text in samples:
            for strict in (False, True):
                os.environ["CS336_DISABLE_CPP"] = "1"
                py_c4 = quality.clean_c4_lines(text, strict_terminal_punct=strict)
                os.environ["CS336_DISABLE_CPP"] = "0"
                cpp_c4 = quality.clean_c4_lines(text, strict_terminal_punct=strict)
                assert cpp_c4 == py_c4

            os.environ["CS336_DISABLE_CPP"] = "1"
            py_g = quality.gopher_quality_filter(text)
            py_e = quality.extended_quality_filter(text)
            os.environ["CS336_DISABLE_CPP"] = "0"
            cpp_g = quality.gopher_quality_filter(text)
            cpp_e = quality.extended_quality_filter(text)
            assert cpp_g == py_g
            assert cpp_e == py_e
    finally:
        if prev is None:
            os.environ.pop("CS336_DISABLE_CPP", None)
        else:
            os.environ["CS336_DISABLE_CPP"] = prev


def test_rolling_ngrams_and_minhash_match_python() -> None:
    text = (FIXTURES / "high_quality_wiki_reference.txt").read_text(encoding="utf-8")
    ascii_text = text.encode("ascii", "ignore").decode("ascii")
    tokens = dedup.normalize_text(ascii_text).split()

    py_ng = dedup.rolling_ngram_hashes_uint64(tokens, 13)
    cpp_ng = np.frombuffer(cpp.rolling_ngram_hashes_bytes(ascii_text, 13), dtype=np.uint64)
    assert np.array_equal(cpp_ng, py_ng)

    # Short doc (<13 words) should return empty for decontamination
    assert cpp.rolling_ngram_hashes_bytes("too few words here", 13) == b""

    params = dedup._generate_multiply_shift_params(128, seed=42)
    py_mh = dedup.compute_minhash_signature_from_tokens(tokens, 5, 128, hash_params=params)
    cpp_mh = np.frombuffer(
        cpp.minhash_from_text(ascii_text, 5, params[0], params[1]), dtype=np.uint32
    )
    assert np.array_equal(cpp_mh, py_mh)


def test_process_wet_stream_synthetic() -> None:
    good_article = (
        "The history of distributed systems spans several decades of computer science research. "
        "Modern clusters rely on consensus algorithms, fault tolerance, and careful network design to operate reliably at scale.\n"
        "Engineers evaluate throughput, tail latency, and memory bandwidth when designing data processing pipelines for large language models. "
        "When hardware resources are constrained by container quotas, eliminating interpreter overhead yields substantial efficiency gains.\n"
        "Careful benchmarking across representative datasets ensures that algorithmic optimizations preserve exact filtering semantics without introducing regressions."
    )
    warc_bytes = b""
    for url, body in [
        ("https://www.bbc.co.uk/news/tech-123", good_article),
        ("https://example.com/wp-login", good_article),
        ("https://sub.example.com/short", "Too short."),
        ("https://blog.openai.com/article", good_article),
    ]:
        b = body.encode("utf-8")
        hdr = (
            f"WARC/1.0\r\n"
            f"WARC-Type: conversion\r\n"
            f"WARC-Target-URI: {url}\r\n"
            f"Content-Length: {len(b)}\r\n\r\n"
        ).encode("utf-8")
        warc_bytes += hdr + b + b"\r\n\r\n"

    gz_in = io.BytesIO(gzip.compress(warc_bytes))
    gz_out = io.BytesIO()

    def mock_lid(text: str, k: int, th: float, err: str):
        assert text.endswith("\n") and "\n" not in text[:-1]
        return [(0.95, "__label__en")]

    def mock_safe(text: str, k: int, th: float, err: str):
        return [(0.01, "__label__non-nsfw")]

    with gzip.open(gz_in, "rb") as fin, gzip.open(gz_out, "wb") as fout:
        stats = cpp.process_wet_stream(
            fin.read,
            fout.write,
            mock_lid,
            mock_safe,
            mock_safe,
            250,
            500_000,
            0.15,
            0.80,
            1200,
            True,
            50_000,
            3,
            False,
            0.80,
            0.80,
            2500,
        )

    assert stats["total_records"] == 4
    assert stats["drop_url_blocklist"] == 1
    assert stats["drop_length_bounds"] == 1
    assert stats["kept_docs"] == 2

    docs = [
        json.loads(line)
        for line in gzip.decompress(gz_out.getvalue()).decode("utf-8").splitlines()
    ]
    assert [d["domain"] for d in docs] == ["bbc.co.uk", "openai.com"]
