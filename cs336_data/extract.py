"""HTML-to-text extraction utilities using Resiliparse."""

from __future__ import annotations

from resiliparse.extract.html2text import extract_plain_text
from resiliparse.parse.encoding import detect_encoding


def extract_text_from_html_bytes(html_bytes: bytes) -> str:
    """Decode raw HTML bytes (UTF-8 with Resiliparse encoding fallback) and extract plain text."""
    try:
        html_str = html_bytes.decode("utf-8")
    except UnicodeDecodeError:
        encoding = detect_encoding(html_bytes) or "utf-8"
        html_str = html_bytes.decode(encoding, errors="replace")
    return extract_plain_text(html_str)
