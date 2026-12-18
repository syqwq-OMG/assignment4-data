"""End-to-end integration test for the full Stage 1-8 WET data cleaning pipeline."""

from __future__ import annotations

import gzip
import io
from pathlib import Path

import numpy as np
import tiktoken
from warcio.statusandheaders import StatusAndHeaders
from warcio.warcwriter import WARCWriter

from scripts.data_pipeline.stage0_eda import analyze_paloma_bin
from scripts.data_pipeline.stage1_to_5_filter_wets import FilterConfig, run_filter_pipeline
from scripts.data_pipeline.stage6_dedup_and_decontaminate import run_dedup_and_decontamination
from scripts.data_pipeline.stage7_train_and_score_quality import (
    score_and_select_documents,
    train_paloma_classifier,
)
from scripts.data_pipeline.stage8_shuffle_and_tokenize import EOS_TOKEN_ID, shuffle_and_tokenize


def _make_clean_article(topic: str, extra: str = "") -> str:
    return (
        f"Home | About | Contact\n"
        f"Accept cookies to continue using this website.\n"
        f"This comprehensive article examines {topic} in modern scientific research and public policy. "
        f"Researchers across multiple universities have documented consistent improvements in methodology "
        f"and reproducibility over the past decade.\n"
        f"Furthermore, independent evaluations confirm that transparent data curation practices "
        f"substantially strengthen downstream language modeling performance across diverse web domains. "
        f"Careful analysis of {topic} reveals how structured prose supports generalization. {extra}\n"
        f"In conclusion, systematic empirical testing remains essential for building reliable models "
        f"that serve educational and technical communities effectively.\n"
        f"Copyright 2024 Example Corp. All Rights Reserved.\n"
    )


def _write_synthetic_wet(wet_path: Path, records: list[tuple[str, str]]) -> None:
    with gzip.open(wet_path, "wb") as gz_out:
        writer = WARCWriter(gz_out, gzip=False)
        for url, text in records:
            payload = text.encode("utf-8")
            warc_headers = StatusAndHeaders(
                "WARC/1.0",
                [
                    ("WARC-Type", "conversion"),
                    ("WARC-Target-URI", url),
                    ("Content-Type", "text/plain"),
                    ("Content-Length", str(len(payload))),
                ],
                protocol="WARC/1.0",
            )
            rec = writer.create_warc_record(
                uri=url,
                record_type="conversion",
                payload=io.BytesIO(payload),
                length=len(payload),
                warc_headers_dict={
                    "WARC-Target-URI": url,
                    "Content-Type": "text/plain",
                },
            )
            writer.write_record(rec)


def _write_synthetic_paloma_bin(bin_path: Path, docs: list[str]) -> None:
    enc = tiktoken.get_encoding("gpt2")
    all_ids: list[int] = []
    for doc in docs:
        all_ids.extend(enc.encode(doc, disallowed_special=()))
        all_ids.append(EOS_TOKEN_ID)
    np.asarray(all_ids, dtype=np.uint16).tofile(bin_path)


def test_full_data_cleaning_pipeline_e2e(tmp_path: Path):
    raw_dir = tmp_path / "raw_wets"
    raw_dir.mkdir()
    valid_bin = tmp_path / "paloma_valid.bin"

    val_doc_leaked = (
        "Quantum error correction relies on redundant physical qubits arranged in topological surface codes. "
        "Fault tolerant thresholds determine when logical error rates decrease exponentially with code distance. "
        "Recent laboratory demonstrations achieved break even coherence times across superconducting lattices."
    )
    paloma_docs = [
        val_doc_leaked,
        "Historical linguistics traces systematic sound shifts across Indo European language families over millennia. "
        "Comparative reconstruction combines philological manuscripts with statistical phylogenetic models. "
        "Scholars verify cognates by analyzing regular phonological correspondences.",
        "Marine biologists study deep sea hydrothermal vents where chemosynthetic bacteria form primary food webs. "
        "Extreme pressure and mineral rich plumes sustain unique ecosystems independent of solar photosynthesis. "
        "Autonomous submersibles map these habitats with high resolution sonar.",
        "Urban transportation planners evaluate light rail corridors to reduce commuter congestion and emissions. "
        "Integrated fare systems and dedicated right of way lanes improve schedule reliability during peak hours. "
        "Longitudinal surveys show increased ridership when stations connect directly to residential neighborhoods.",
    ]
    _write_synthetic_paloma_bin(valid_bin, paloma_docs)

    # Stage 0 EDA check
    eda = analyze_paloma_bin(valid_bin, num_samples=2)
    assert eda["num_docs"] == 4
    assert eda["total_tokens"] > 100

    # Build synthetic WET with: good English articles, duplicates, leaked val doc, non-English, blocked URL, short junk
    art_a = _make_clean_article("renewable energy grids")
    art_b = _make_clean_article("computational biology")
    art_c = _make_clean_article("classical astronomy")
    art_d = _make_clean_article("distributed databases")
    art_a_fuzzy = _make_clean_article("renewable energy grids", extra="Minor trailing note.")

    wet_records = [
        ("https://example.org/article-a", art_a),
        ("https://example.org/article-a-dup", art_a),  # exact text dup
        ("https://example.org/article-a-fuzzy", art_a_fuzzy),  # fuzzy dup
        ("https://example.org/article-b", art_b),
        ("https://example.org/article-c", art_c),
        ("https://example.org/article-d", art_d),
        ("https://example.org/leaked-val", val_doc_leaked + "\n" + art_b),  # contaminated!
        ("https://bad-casino.example.com/slots", art_b),  # blocked URL
        ("https://zh.example.org/page", "欢迎来到我们的网站，这里有很多中文内容，用来测试语言识别过滤模块。" * 20),  # non-ASCII
        ("https://es.example.org/page", "Bienvenido a nuestro sitio web oficial donde publicamos articulos cientificos y noticias diarias sobre tecnologia moderna. " * 6),  # non-English Latin
        ("https://example.org/short", "Too short."),  # short
    ]
    _write_synthetic_wet(raw_dir / "sample_0000.warc.wet.gz", wet_records)

    # Stages 1-5: Filter WETs (skip harmful for speed in unit test; harmful tested in test_toxicity.py)
    stage5_dir = tmp_path / "stage5_filtered"
    cfg = FilterConfig(skip_harmful=True, en_threshold=0.70)
    filter_report = run_filter_pipeline(
        input_dir=raw_dir, output_dir=stage5_dir, config=cfg, num_workers=1
    )
    assert filter_report["counts"]["drop_url_blocklist"] == 1
    assert filter_report["counts"]["drop_non_ascii"] == 1
    assert filter_report["counts"]["drop_non_english"] == 1
    assert filter_report["counts"]["drop_length_bounds"] == 1
    assert filter_report["counts"]["kept_docs"] == 7

    # Stage 6: Dedup + Validation Decontamination
    stage6_dir = tmp_path / "stage6_dedup"
    dedup_report = run_dedup_and_decontamination(
        input_dir=stage5_dir,
        output_dir=stage6_dir,
        valid_bin=valid_bin,
        max_line_freq=10,
        min_words_after_line_dedup=30,
        num_hashes=128,
        num_bands=16,
        minhash_ngrams=5,
        jaccard_threshold=0.75,
        decontam_ngrams=8,
    )
    assert dedup_report["counts"]["drop_exact_doc_dup"] == 1
    assert dedup_report["counts"]["drop_validation_contaminated"] == 1
    assert dedup_report["counts"]["drop_minhash_fuzzy_dup"] == 1
    assert dedup_report["counts"]["kept_docs"] == 4

    # Stage 7: Train Paloma-aligned fastText classifier + score & select
    model_path = tmp_path / "paloma_quality.bin"
    train_metrics = train_paloma_classifier(
        valid_bin=valid_bin,
        cc_input_dir=stage6_dir,
        output_model_path=model_path,
        epoch=5,
        min_count=1,
    )
    assert model_path.exists()
    assert train_metrics["num_pos_train"] >= 1

    stage7_dir = tmp_path / "stage7_selected"
    score_report = score_and_select_documents(
        input_dir=stage6_dir,
        output_dir=stage7_dir,
        paloma_model_path=model_path,
        max_domain_fraction=None,
    )
    assert score_report["selected_docs"] == 4

    # Stage 8: Global shuffle + GPT-2 uint16 tokenization
    out_bin = tmp_path / "train_clean.bin"
    tok_report = shuffle_and_tokenize(
        input_dir=stage7_dir,
        output_bin=out_bin,
        num_workers=1,
    )
    assert out_bin.exists()
    assert tok_report["num_docs"] == 4
    tokens = np.fromfile(out_bin, dtype=np.uint16)
    assert len(tokens) == tok_report["total_tokens"]
    assert int(np.sum(tokens == EOS_TOKEN_ID)) == 4
