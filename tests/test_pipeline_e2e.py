"""End-to-end integration test for the full Stage 1-8 WET data cleaning pipeline."""

from __future__ import annotations

import gzip
import io
from pathlib import Path

import numpy as np
import tiktoken
from warcio.statusandheaders import StatusAndHeaders
from warcio.warcwriter import WARCWriter

from scripts.data_pipeline.run_pipeline import run_end_to_end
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


def test_pipeline_checkpoint_resume(tmp_path: Path):
    """Verify per-shard & per-pass checkpoint/resume across Stages 1-8 and run_end_to_end."""
    raw_dir = tmp_path / "raw_wets"
    raw_dir.mkdir()
    valid_bin = tmp_path / "paloma_valid.bin"

    paloma_docs = [
        "Statistical mechanics connects microscopic particle interactions to macroscopic thermodynamic observables. "
        "Partition functions encode equilibrium free energies across phase transitions in condensed matter. "
        "Numerical Monte Carlo simulations validate analytical critical exponents.",
        "Modern compiler optimization passes analyze control flow graphs to eliminate redundant computations. "
        "Static single assignment form simplifies register allocation and loop invariant code motion. "
        "Profile guided optimizations further improve branch prediction accuracy on server workloads.",
    ]
    _write_synthetic_paloma_bin(valid_bin, paloma_docs)

    art1 = (
        "Quantum chemistry applies wave mechanics to explain covalent bonding and molecular orbital geometry in great detail. "
        "Density functional theory approximates electronic exchange correlation energies for large organic catalysts and metal complexes. "
        "Computational chemists benchmark basis sets against high precision coupled cluster reference calculations across the periodic table. "
        "Modern GPU clusters accelerate ab initio molecular dynamics across picosecond reaction trajectories in solution. "
        "These advances allow researchers to predict reaction barriers and spectroscopic properties before laboratory synthesis begins."
    )
    art2 = (
        "Modern compiler engineering transforms abstract syntax trees into optimized machine instructions with minimal overhead. "
        "Register allocators color interference graphs to minimize expensive memory spills inside performance critical inner loops. "
        "Vectorization passes pack scalar floating point operations into wide SIMD lanes to maximize arithmetic throughput on modern processors. "
        "Continuous benchmark suites detect code generation regressions across diverse target architectures and operating systems. "
        "Well engineered toolchains enable developers to write readable high level software without sacrificing native execution speed."
    )
    art3 = (
        "Physical oceanography investigates thermohaline circulation currents that transport thermal energy across polar and equatorial basins. "
        "Autonomous profiling floats measure salinity and temperature gradients from surface waters down to deep abyssal plains. "
        "Satellite altimetry monitors mesoscale eddies that govern regional nutrient mixing and marine primary productivity worldwide. "
        "Coupled atmosphere and ocean models project multi decadal sea level rise under alternative greenhouse emission scenarios. "
        "Long term observational arrays remain vital for calibrating numerical forecasts of coastal climate variability."
    )
    art4 = (
        "Structural geology interprets rock deformation patterns formed along convergent tectonic plate boundaries over geologic time. "
        "Field geologists map anticlines, thrust faults, and metamorphic foliations across rugged alpine mountain belts and plateaus. "
        "Radiometric zircon dating constrains the absolute timing of crustal thickening, magmatism, and subsequent tectonic exhumation. "
        "Seismic reflection surveys image deep sedimentary strata beneath continental margins and adjacent foreland basins cleanly. "
        "Integrating field measurements with mechanical modeling clarifies how lithospheric stresses shape regional landscapes."
    )

    # Create 2 WET shards so we can simulate partial completion / mid-run resume
    _write_synthetic_wet(
        raw_dir / "part_0000.warc.wet.gz",
        [("https://a.org/1", art1), ("https://a.org/2", art2)],
    )
    _write_synthetic_wet(
        raw_dir / "part_0001.warc.wet.gz",
        [("https://b.org/3", art3), ("https://b.org/4", art4), ("https://b.org/dup", art1)],
    )

    work_dir = tmp_path / "work"
    stage1_5_dir = work_dir / "stage1_5"

    # 1. Stage 1-5 partial run (1 file) -> resume (2 files)
    cfg = FilterConfig(skip_harmful=True, en_threshold=0.70)
    r_part = run_filter_pipeline(
        input_dir=raw_dir, output_dir=stage1_5_dir, config=cfg, max_files=1, num_workers=1, resume=True
    )
    assert r_part["counts"]["kept_docs"] == 2
    shard0_mtime = (stage1_5_dir / "part_0000.jsonl.gz").stat().st_mtime_ns

    r_full = run_filter_pipeline(
        input_dir=raw_dir, output_dir=stage1_5_dir, config=cfg, num_workers=1, resume=True
    )
    assert r_full["counts"]["kept_docs"] == 5
    # Verify shard 0 was skipped via checkpoint (mtime unchanged)
    assert (stage1_5_dir / "part_0000.jsonl.gz").stat().st_mtime_ns == shard0_mtime

    # 2. Stage 6 mid-pass resume: run with keep_checkpoints=True, remove final stats & 1 sig file, resume
    stage6_dir = work_dir / "stage6"
    r6_first = run_dedup_and_decontamination(
        input_dir=stage1_5_dir,
        output_dir=stage6_dir,
        valid_bin=valid_bin,
        max_line_freq=10,
        min_words_after_line_dedup=30,
        jaccard_threshold=0.75,
        decontam_ngrams=8,
        num_workers=1,
        checkpoint_every=1,
        keep_checkpoints=True,
        resume=True,
    )
    assert r6_first["counts"]["drop_exact_doc_dup"] == 1
    assert r6_first["counts"]["kept_docs"] == 4

    # Simulate interruption right before finishing Pass 3a/3b/4 (keep Pass 1 & Pass 2 & sig_00000)
    (stage6_dir / "dedup_stats.json").unlink()
    (stage6_dir / "_ckpt_stage6" / "lsh_done.json").unlink()
    (stage6_dir / "_ckpt_stage6" / "kept_mask.npy").unlink()
    sig0 = stage6_dir / "_ckpt_stage6" / "sigs" / "sig_00000.npz"
    sig1 = stage6_dir / "_ckpt_stage6" / "sigs" / "sig_00001.npz"
    sig0_mtime = sig0.stat().st_mtime_ns
    sig1.unlink()

    r6_resumed = run_dedup_and_decontamination(
        input_dir=stage1_5_dir,
        output_dir=stage6_dir,
        valid_bin=valid_bin,
        max_line_freq=10,
        min_words_after_line_dedup=30,
        jaccard_threshold=0.75,
        decontam_ngrams=8,
        num_workers=1,
        checkpoint_every=1,
        keep_checkpoints=False,
        resume=True,
    )
    assert r6_resumed["counts"]["kept_docs"] == 4
    assert r6_resumed["counts"]["drop_exact_doc_dup"] == 1
    # Checkpoint dir is cleaned up after successful completion
    assert not (stage6_dir / "_ckpt_stage6").exists()
    assert sig0_mtime > 0

    # 3. Full orchestrator run_end_to_end + idempotent resume run
    s1 = run_end_to_end(
        input_dir=raw_dir,
        work_dir=work_dir,
        valid_bin=valid_bin,
        num_workers=1,
        en_threshold=0.70,
        skip_harmful=True,
        max_line_freq=10,
        jaccard_threshold=0.75,
        decontam_ngrams=8,
        target_tokens=100_000,
        max_domain_fraction=None,
        resume=True,
    )
    bin_mtime = (work_dir / "train_clean.bin").stat().st_mtime_ns
    assert s1["stage8"]["num_docs"] == 4

    s2 = run_end_to_end(
        input_dir=raw_dir,
        work_dir=work_dir,
        valid_bin=valid_bin,
        num_workers=1,
        en_threshold=0.70,
        skip_harmful=True,
        max_line_freq=10,
        jaccard_threshold=0.75,
        decontam_ngrams=8,
        target_tokens=100_000,
        max_domain_fraction=None,
        resume=True,
    )
    assert s2["stage8"]["total_tokens"] == s1["stage8"]["total_tokens"]
    assert (work_dir / "train_clean.bin").stat().st_mtime_ns == bin_mtime
