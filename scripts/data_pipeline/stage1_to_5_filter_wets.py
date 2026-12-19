"""Stages 1-5: Parallel Common Crawl WET filtering pipeline.

Funnel order (cheap -> expensive):
  Stage 1: Streaming fastwarc parse + URL/domain pre-filter + length & ASCII bounds
  Stage 2: fastText lid.176.bin English language identification
  Stage 3: C4-aligned line-level boilerplate stripping
  Stage 4: Extended Gopher + C4 + FineWeb quality heuristics
  Stage 5: Dolma fastText NSFW & toxic/hate-speech filtering
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import math
import os
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from fastwarc.warc import ArchiveIterator, WarcRecordType
from tldextract import TLDExtract
from tqdm import tqdm

from cs336_data.common import detect_effective_cpus
from cs336_data.harmful import _load_fasttext_model, classify_nsfw, classify_toxic_speech
from cs336_data.langid import _load_lid_model, identify_language, resolve_classifier_path
from cs336_data.quality import clean_c4_lines, extended_quality_filter

try:
    from cs336_data import _cpp_accel as _cpp
except ImportError:
    _cpp = None

try:
    from isal import igzip as _gz_mod
except ImportError:
    _gz_mod = gzip

# Blocked URL path/domain substrings (compiled single C regex)
_BLOCKED_URL_SUBSTRINGS = (
    "/wp-login",
    "/wp-admin",
    "/cart",
    "/checkout",
    "/my-account",
    "/login",
    "/signup",
    "/register",
    "porn",
    "xxx",
    "xvideos",
    "xnxx",
    "pornhub",
    "redtube",
    "casino",
    "gambling",
    "bet365",
    "escort",
    "camgirl",
    "hentai",
)
_BLOCKED_URL_RE = re.compile(
    "|".join(re.escape(tok) for tok in _BLOCKED_URL_SUBSTRINGS), re.IGNORECASE
)

# Worker-local TLD extractor (avoids network fetches during extraction)
_TLD_EXTRACT: TLDExtract | None = None


def _get_tld_extractor() -> TLDExtract:
    global _TLD_EXTRACT
    if _TLD_EXTRACT is None:
        _TLD_EXTRACT = TLDExtract(suffix_list_urls=())
    return _TLD_EXTRACT


@dataclass
class FilterConfig:
    min_chars: int = 250
    max_chars: int = 500_000
    max_non_ascii_ratio: float = 0.15
    en_threshold: float = 0.80
    lid_max_chars: int = 1200
    strict_c4_lines: bool = False
    max_words: int = 50_000
    min_sentences: int = 3
    skip_harmful: bool = False
    nsfw_threshold: float = 0.80
    toxic_threshold: float = 0.80
    harmful_max_chars: int = 2500
    lid_model_path: str | None = None
    nsfw_model_path: str | None = None
    toxic_model_path: str | None = None


def _is_blocked_url(url: str) -> bool:
    return bool(url and _BLOCKED_URL_RE.search(url))


def _extract_domain(url: str) -> str:
    if not url:
        return ""
    ext = _get_tld_extractor()(url)
    return ext.top_domain_under_public_suffix or ext.domain or ""


def _non_ascii_ratio(text: str) -> float:
    sample = text[:4000]
    if not sample:
        return 1.0
    if sample.isascii():
        return 0.0
    return (len(sample) - len(sample.encode("ascii", "ignore"))) / len(sample)


def process_single_wet_file(
    wet_path: Path,
    output_path: Path,
    config: FilterConfig,
    *,
    resume: bool = True,
) -> dict[str, int]:
    """Filter one .warc.wet.gz file through Stages 1-5 and write kept docs to .jsonl.gz."""
    stats_sidecar = output_path.with_suffix(".stats.json")
    if resume and output_path.exists() and stats_sidecar.exists():
        try:
            return json.loads(stats_sidecar.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass

    stats: Counter[str] = Counter()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")

    use_cpp = _cpp is not None and os.environ.get("CS336_DISABLE_CPP") != "1"
    if use_cpp:
        lid_path = resolve_classifier_path(
            "lid.176.bin",
            env_var="CS336_LID_MODEL_PATH",
            explicit_path=config.lid_model_path,
        )
        lid_predict_fn = _load_lid_model(str(lid_path)).f.predict

        if not config.skip_harmful:
            nsfw_path = resolve_classifier_path(
                "dolma_fasttext_nsfw_jigsaw_model.bin",
                env_var="CS336_NSFW_MODEL_PATH",
                explicit_path=config.nsfw_model_path,
            )
            toxic_path = resolve_classifier_path(
                "dolma_fasttext_hatespeech_jigsaw_model.bin",
                env_var="CS336_TOXIC_MODEL_PATH",
                explicit_path=config.toxic_model_path,
            )
            nsfw_predict_fn = _load_fasttext_model(str(nsfw_path)).f.predict
            toxic_predict_fn = _load_fasttext_model(str(toxic_path)).f.predict
        else:
            nsfw_predict_fn = None
            toxic_predict_fn = None

        with (
            _gz_mod.open(wet_path, "rb") as raw_in,
            _gz_mod.open(tmp_path, "wb", compresslevel=2) as out_f,
        ):
            stats_dict = _cpp.process_wet_stream(
                raw_in.read,
                out_f.write,
                lid_predict_fn,
                nsfw_predict_fn,
                toxic_predict_fn,
                config.min_chars,
                config.max_chars,
                config.max_non_ascii_ratio,
                config.en_threshold,
                config.lid_max_chars,
                config.strict_c4_lines,
                config.max_words,
                config.min_sentences,
                config.skip_harmful,
                config.nsfw_threshold,
                config.toxic_threshold,
                config.harmful_max_chars,
            )

        tmp_path.replace(output_path)
        stats_sidecar.write_text(json.dumps(stats_dict), encoding="utf-8")
        return stats_dict

    min_chars = config.min_chars
    max_chars = config.max_chars
    max_raw_bytes = max_chars * 4
    max_non_ascii = config.max_non_ascii_ratio
    en_threshold = config.en_threshold
    strict_c4 = config.strict_c4_lines
    max_words = config.max_words
    min_sentences = config.min_sentences
    skip_harmful = config.skip_harmful
    nsfw_threshold = config.nsfw_threshold
    toxic_threshold = config.toxic_threshold
    lid_model = config.lid_model_path
    nsfw_model = config.nsfw_model_path
    toxic_model = config.toxic_model_path

    with (
        open(wet_path, "rb") as raw_in,
        _gz_mod.open(tmp_path, "wt", encoding="utf-8", compresslevel=2) as out_f,
    ):
        for rec in ArchiveIterator(raw_in, record_types=WarcRecordType.conversion):
            stats["total_records"] += 1
            url = rec.headers.get("WARC-Target-URI", "")

            # Stage 1a: URL pre-filter
            if url and _BLOCKED_URL_RE.search(url):
                stats["drop_url_blocklist"] += 1
                continue

            raw_bytes = rec.reader.read()
            raw_len = len(raw_bytes)
            if raw_len < min_chars or raw_len > max_raw_bytes:
                stats["drop_length_bounds"] += 1
                continue

            text = raw_bytes.decode("utf-8", errors="replace")
            text_len = len(text)
            if text_len < min_chars or text_len > max_chars:
                stats["drop_length_bounds"] += 1
                continue

            head = text[:4000]
            if "\ufffd" in head and head.count("\ufffd") > 5:
                stats["drop_encoding_noise"] += 1
                continue

            if not head.isascii():
                if ((len(head) - len(head.encode("ascii", "ignore"))) / len(head)) > max_non_ascii:
                    stats["drop_non_ascii"] += 1
                    continue

            # Stage 2: Language identification
            lang, lang_score = identify_language(
                text, model_path=lid_model, max_chars=config.lid_max_chars
            )
            if lang != "en" or lang_score < en_threshold:
                stats["drop_non_english"] += 1
                continue

            # Stage 3: C4-aligned line-level boilerplate stripping
            cleaned = clean_c4_lines(text, strict_terminal_punct=strict_c4)
            if len(cleaned) < min_chars:
                stats["drop_c4_line_clean"] += 1
                continue

            # Stage 4: Extended Gopher + C4 + FineWeb heuristic quality filters
            if not extended_quality_filter(
                cleaned, max_words=max_words, min_sentences=min_sentences
            ):
                stats["drop_quality_heuristics"] += 1
                continue

            # Stage 5: Harmful content filtering (NSFW + Toxic speech)
            if not skip_harmful:
                nsfw_label, nsfw_score = classify_nsfw(
                    cleaned, model_path=nsfw_model, max_chars=config.harmful_max_chars
                )
                if nsfw_label == "nsfw" and nsfw_score >= nsfw_threshold:
                    stats["drop_nsfw"] += 1
                    continue

                toxic_label, toxic_score = classify_toxic_speech(
                    cleaned, model_path=toxic_model, max_chars=config.harmful_max_chars
                )
                if toxic_label == "toxic" and toxic_score >= toxic_threshold:
                    stats["drop_toxic"] += 1
                    continue

            domain = _extract_domain(url)
            record_obj = {
                "url": url,
                "domain": domain,
                "lang_score": round(lang_score, 4),
                "text": cleaned,
            }
            out_f.write(json.dumps(record_obj, ensure_ascii=False) + "\n")
            stats["kept_docs"] += 1
            stats["kept_chars"] += len(cleaned)

    tmp_path.replace(output_path)
    stats_dict = dict(stats)
    stats_sidecar.write_text(json.dumps(stats_dict), encoding="utf-8")
    return stats_dict


def _worker_entry(args_tuple: tuple[Path, Path, FilterConfig, bool]) -> dict[str, int]:
    wet_path, output_path, config, resume = args_tuple
    return process_single_wet_file(wet_path, output_path, config, resume=resume)


def run_filter_pipeline(
    input_dir: Path,
    output_dir: Path,
    config: FilterConfig,
    max_files: int | None = None,
    num_workers: int | None = None,
    resume: bool = True,
) -> dict:
    wet_files = sorted(input_dir.glob("*.warc.wet.gz"))
    if not wet_files:
        wet_files = sorted(input_dir.glob("*.wet.gz"))
    if max_files is not None:
        wet_files = wet_files[:max_files]
    if not wet_files:
        raise FileNotFoundError(f"No .warc.wet.gz or .wet.gz files found in {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    workers = num_workers or max(1, min(detect_effective_cpus(), len(wet_files)))

    jobs = [
        (
            wet_path,
            output_dir / f"{wet_path.stem.replace('.warc.wet', '')}.jsonl.gz",
            config,
            resume,
        )
        for wet_path in wet_files
    ]

    t0 = time.perf_counter()
    totals: Counter[str] = Counter()

    if workers == 1:
        for job in tqdm(jobs, desc="Filtering WETs"):
            totals.update(_worker_entry(job))
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_worker_entry, job) for job in jobs]
            for fut in tqdm(
                concurrent.futures.as_completed(futures),
                total=len(futures),
                desc="Filtering WETs",
            ):
                totals.update(fut.result())

    elapsed = time.perf_counter() - t0
    total_recs = totals.get("total_records", 0)
    kept_docs = totals.get("kept_docs", 0)
    report = {
        "num_files_processed": len(wet_files),
        "num_workers": workers,
        "elapsed_seconds": round(elapsed, 2),
        "est_1000_files_hours": round((elapsed / len(wet_files)) * 1000 / 3600, 2),
        "config": asdict(config),
        "counts": dict(totals),
        "retention_rate": round(kept_docs / total_recs, 4) if total_recs else 0.0,
    }
    stats_path = output_dir / "filter_stats.json"
    stats_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Stages 1-5 parallel Common Crawl WET filtering.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--en-threshold", type=float, default=0.80)
    parser.add_argument("--strict-c4-lines", action="store_true")
    parser.add_argument("--nsfw-threshold", type=float, default=0.80)
    parser.add_argument("--toxic-threshold", type=float, default=0.80)
    parser.add_argument("--skip-harmful", action="store_true")
    parser.add_argument("--no-resume", action="store_true", help="Reprocess even if output shard exists.")
    parser.add_argument("--lid-model", type=str, default=None)
    parser.add_argument("--nsfw-model", type=str, default=None)
    parser.add_argument("--toxic-model", type=str, default=None)
    args = parser.parse_args()

    cfg = FilterConfig(
        en_threshold=args.en_threshold,
        strict_c4_lines=args.strict_c4_lines,
        nsfw_threshold=args.nsfw_threshold,
        toxic_threshold=args.toxic_threshold,
        skip_harmful=args.skip_harmful,
        lid_model_path=args.lid_model,
        nsfw_model_path=args.nsfw_model,
        toxic_model_path=args.toxic_model,
    )
    report = run_filter_pipeline(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        config=cfg,
        max_files=args.max_files,
        num_workers=args.num_workers,
        resume=not args.no_resume,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
