"""Personally Identifiable Information (PII) masking utilities."""

from __future__ import annotations

import re

EMAIL_PLACEHOLDER = "|||EMAIL_ADDRESS|||"
PHONE_PLACEHOLDER = "|||PHONE_NUMBER|||"
IP_PLACEHOLDER = "|||IP_ADDRESS|||"

# Standard email regex matching user@domain.tld while avoiding trailing punctuation.
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])"
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"
    r"(?![A-Za-z0-9._%+-])"
)

# Common US phone number formats:
#   2831823829, (283)-182-3829, (283) 182 3829, 283-182-3829, 283.182.3829, +1-283-182-3829
_PHONE_RE = re.compile(
    r"(?<!\d)"
    r"(?:\+?1[\s.-]?)?"
    r"(?:\(\d{3}\)[\s.-]?|\d{3}[\s.-]?)"
    r"\d{3}[\s.-]?\d{4}"
    r"(?!\d)"
)

# Valid IPv4 octet (0-255)
_OCTET = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
_IPV4_RE = re.compile(
    rf"(?<![\d.])(?:{_OCTET}\.){{3}}{_OCTET}(?!\d|\.\d)"
)


def mask_emails(text: str) -> tuple[str, int]:
    """Replace email addresses with '|||EMAIL_ADDRESS|||' and return (masked_text, count)."""
    return _EMAIL_RE.subn(EMAIL_PLACEHOLDER, text)


def mask_phone_numbers(text: str) -> tuple[str, int]:
    """Replace US phone numbers with '|||PHONE_NUMBER|||' and return (masked_text, count)."""
    return _PHONE_RE.subn(PHONE_PLACEHOLDER, text)


def mask_ips(text: str) -> tuple[str, int]:
    """Replace IPv4 addresses with '|||IP_ADDRESS|||' and return (masked_text, count)."""
    return _IPV4_RE.subn(IP_PLACEHOLDER, text)
