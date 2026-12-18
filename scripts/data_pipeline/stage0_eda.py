"""Stage 0: Exploratory Data Analysis on Paloma validation .bin and sample raw CC WET files."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import tiktoken
from fastwarc.warc import ArchiveIterator, WarcRecordType

_SENTENCE_END_RE = re.compile(r"[.!?][\"'”’)\]]*$")


def analyze_paloma_bin(bin_path: Path, num_samples: int = 5, eos_token_id: int = 50256) -> dict:
    enc = tiktoken.get_encoding("gpt2")
    tokens = np.fromfile(bin_path, dtype=np.uint16)
    eos_positions = np.flatnonzero(tokens == eos_token_id)

    doc_token_lens: list[int] = []
    doc_word_lens: list[int] = []
    doc_line_counts: list[int] = []
    term_punct_ratios: list[float] = []
    samples: list[str] = []

    start = 0
    for end in eos_positions:
        if end > start:
            tok_slice = tokens[start:end]
            doc_token_lens.append(len(tok_slice))
            text = enc.decode(tok_slice.tolist())
            words = text.split()
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            doc_word_lens.append(len(words))
            doc_line_counts.append(len(lines))
            if lines:
                term_punct_ratios.append(
                    sum(1 for ln in lines if _SENTENCE_END_RE.search(ln)) / len(lines)
                )
            if len(samples) < num_samples:
                samples.append(text[:400])
        start = int(end) + 1

    stats = {
        "path": str(bin_path),
        "total_tokens": int(len(tokens)),
        "num_docs": len(doc_token_lens),
        "token_len_p10_p50_p90": (
            [float(x) for x in np.percentile(doc_token_lens, [10, 50, 90])]
            if doc_token_lens
            else []
        ),
        "word_len_p10_p50_p90": (
            [float(x) for x in np.percentile(doc_word_lens, [10, 50, 90])]
            if doc_word_lens
            else []
        ),
        "mean_lines_per_doc": float(np.mean(doc_line_counts)) if doc_line_counts else 0.0,
        "mean_terminal_punct_ratio": (
            float(np.mean(term_punct_ratios)) if term_punct_ratios else 0.0
        ),
        "sample_excerpts": samples,
    }
    return stats


def inspect_wet_file(wet_path: Path, num_records: int = 10) -> list[dict]:
    records: list[dict] = []
    with open(wet_path, "rb") as stream:
        for rec in ArchiveIterator(stream, record_types=WarcRecordType.conversion):
            url = rec.headers.get("WARC-Target-URI", "")
            text = rec.reader.read().decode("utf-8", errors="replace")
            records.append(
                {
                    "url": url,
                    "char_len": len(text),
                    "word_len": len(text.split()),
                    "excerpt": text[:250].replace("\n", " "),
                }
            )
            if len(records) >= num_records:
                break
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 0 EDA for Paloma .bin and raw WET files.")
    parser.add_argument("--valid-bin", type=Path, help="Path to paloma_c4_100_domain.bin")
    parser.add_argument("--wet-file", type=Path, help="Optional path to a sample .warc.wet.gz")
    parser.add_argument("--num-samples", type=int, default=5)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    report: dict = {}
    if args.valid_bin:
        report["paloma_validation"] = analyze_paloma_bin(
            args.valid_bin, num_samples=args.num_samples
        )
    if args.wet_file:
        report["sample_wet_records"] = inspect_wet_file(
            args.wet_file, num_records=args.num_samples
        )

    output_str = json.dumps(report, indent=2, ensure_ascii=False)
    print(output_str)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(output_str, encoding="utf-8")


if __name__ == "__main__":
    main()
