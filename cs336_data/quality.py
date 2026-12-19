"""Quality filtering (Gopher, C4/FineWeb heuristics) and fastText quality classification."""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import fasttext

from cs336_data.common import get_shared_assets_path

try:
    from cs336_data import _cpp_accel as _cpp
except ImportError:
    _cpp = None


def _use_cpp() -> bool:
    return _cpp is not None and os.environ.get("CS336_DISABLE_CPP") != "1"

if hasattr(fasttext.FastText, "eprint"):
    fasttext.FastText.eprint = lambda *args, **kwargs: None

_WORD_RE = re.compile(r"\w+", re.UNICODE)
_ALPHA_RE = re.compile(r"[A-Za-z]")
_SENTENCE_END_RE = re.compile(r"[.!?][\"'”’)\]]*$")
_INLINE_SENTENCE_RE = re.compile(r"[.!?](?:\s|$)")

# Common English stop words (Gopher Appendix A)
_ENGLISH_STOP_WORDS = frozenset({"the", "be", "to", "of", "and", "that", "have", "with"})

# C4 / web boilerplate triggers (compiled single C regex for ~10x faster matching)
_BOILERPLATE_SUBSTRINGS = (
    "javascript",
    "lorem ipsum",
    "cookie policy",
    "cookies policy",
    "accept cookies",
    "uses cookies",
    "privacy policy",
    "terms of use",
    "terms of service",
    "all rights reserved",
    "powered by phpbb",
    "powered by wordpress",
    "sign up for our newsletter",
    "subscribe to our newsletter",
    "log in to check your",
    "forgot your password",
    "create an account",
)
_BOILERPLATE_RE = re.compile(
    "|".join(re.escape(bp) for bp in _BOILERPLATE_SUBSTRINGS), re.IGNORECASE
)

# Bullet-point line prefixes (Gopher)
_BULLET_PREFIXES = ("•", "●", "▪", "▫", "◦", "-", "*", "–", "—")


def _count_alpha_words(words: list[str]) -> int:
    """Count words containing at least one ASCII letter using C-speed fast-path."""
    alpha_search = _ALPHA_RE.search
    count = 0
    for w in words:
        if w.isascii() and w.isalpha():
            count += 1
        elif alpha_search(w):
            count += 1
    return count


def gopher_quality_filter(text: str) -> bool:
    """Apply the core Gopher heuristic quality filters required by CS336 Assignment 4.

    Removes documents that:
    - Contain fewer than 50 or more than 100,000 words.
    - Have a mean word length outside [3, 10] characters.
    - Have more than 30% of lines ending with an ellipsis ('...').
    - Contain fewer than 80% of words with at least one alphabetic character.
    """
    if _use_cpp():
        return bool(_cpp.gopher_quality_filter(text))
    if not text or not text.strip():
        return False

    words = _WORD_RE.findall(text)
    num_words = len(words)
    if num_words < 50 or num_words > 100_000:
        return False

    total_word_chars = sum(map(len, words))
    mean_word_len = total_word_chars / num_words
    if mean_word_len < 3.0 or mean_word_len > 10.0:
        return False

    lines = text.splitlines()
    if lines:
        ellipsis_lines = sum(1 for line in lines if line.rstrip().endswith("..."))
        if (ellipsis_lines / len(lines)) > 0.30:
            return False

    if (_count_alpha_words(words) / num_words) < 0.80:
        return False

    return True


def clean_c4_lines(text: str, strict_terminal_punct: bool = False) -> str:
    """Apply C4-aligned line-level boilerplate stripping and whitespace normalization.

    Args:
        text: Raw document text from Common Crawl WET.
        strict_terminal_punct: If True, drop every line that does not end with terminal
            punctuation (matching strict C4). If False, drop short non-terminal lines
            (< 5 words) while keeping longer headings/titles.
    """
    if _use_cpp():
        return _cpp.clean_c4_lines(text, strict_terminal_punct)
    if not text:
        return ""

    kept_lines: list[str] = []
    bp_search = _BOILERPLATE_RE.search
    sent_search = _SENTENCE_END_RE.search

    for raw_line in text.splitlines():
        words = raw_line.split()
        if not words:
            continue

        num_words = len(words)
        last_word = words[-1]
        has_terminal = bool(sent_search(last_word))
        if strict_terminal_punct:
            if not has_terminal or num_words < 3:
                continue
        else:
            if not has_terminal and num_words < 5:
                continue

        if "{" in raw_line or "}" in raw_line:
            continue

        if bp_search(raw_line):
            continue

        kept_lines.append(" ".join(words))

    return "\n".join(kept_lines)


def _top_ngram_char_fraction(words: list[str], n: int, total_chars: int | None = None) -> float:
    """Return fraction of characters covered by the single most frequent n-gram."""
    num_words = len(words)
    if num_words < n:
        return 0.0
    if total_chars is None:
        total_chars = sum(map(len, words))
    if total_chars == 0:
        return 0.0

    if n == 2:
        counts = Counter(zip(words, words[1:]))
    elif n == 3:
        counts = Counter(zip(words, words[1:], words[2:]))
    elif n == 4:
        counts = Counter(zip(words, words[1:], words[2:], words[3:]))
    else:
        counts = Counter(tuple(words[i : i + n]) for i in range(num_words - n + 1))

    top_ng, top_count = counts.most_common(1)[0]
    if top_count <= 1:
        return 0.0
    top_chars = sum(map(len, top_ng)) * top_count
    return top_chars / total_chars


def extended_quality_filter(
    text: str,
    max_words: int = 50_000,
    min_sentences: int = 3,
) -> bool:
    """Single-pass Extended Gopher + C4 + FineWeb quality filter for production pretraining data."""
    if _use_cpp():
        return bool(_cpp.extended_quality_filter(text, max_words, min_sentences))
    if not text or not text.strip():
        return False

    words = _WORD_RE.findall(text)
    num_words = len(words)
    if num_words < 50 or num_words > max_words or num_words > 100_000:
        return False

    # Mean word length in [3.0, 10.0] (Gopher)
    total_word_chars = sum(map(len, words))
    mean_word_len = total_word_chars / num_words
    if mean_word_len < 3.0 or mean_word_len > 10.0:
        return False

    # Symbol-to-word ratio for '#' and '...' (cheap C string count before scanning words)
    if (text.count("#") / num_words) > 0.10 or (text.count("...") / num_words) > 0.10:
        return False

    raw_lines = text.splitlines()
    if not raw_lines:
        return False

    # Ellipsis line fraction <= 0.30 (Gopher)
    ellipsis_lines = sum(1 for line in raw_lines if line.rstrip().endswith("..."))
    if (ellipsis_lines / len(raw_lines)) > 0.30:
        return False

    lines = [stripped for line in raw_lines if (stripped := line.strip())]
    if not lines:
        return False

    # Bullet-point line fraction <= 0.90
    bullet_lines = sum(1 for line in lines if line.startswith(_BULLET_PREFIXES))
    if (bullet_lines / len(lines)) > 0.90:
        return False

    # Duplicate line fraction <= 0.30 (Gopher Appendix A)
    if len(lines) >= 4:
        if (1.0 - (len(set(lines)) / len(lines))) > 0.30:
            return False

    # Minimum sentence count (C4 rule)
    sent_search = _SENTENCE_END_RE.search
    sentence_count = sum(1 for line in lines if sent_search(line))
    if sentence_count < min_sentences:
        inline_sentences = len(_INLINE_SENTENCE_RE.findall(text))
        if max(sentence_count, inline_sentences) < min_sentences:
            return False

    # Alpha word ratio >= 0.80 (Gopher)
    if (_count_alpha_words(words) / num_words) < 0.80:
        return False

    # Lowercase words once for stop-word check and repetition n-gram filters
    lower_words = [w.lower() for w in words]
    word_set = set(lower_words)
    if len(word_set & _ENGLISH_STOP_WORDS) < 2:
        return False

    # Repetition n-gram filters (Gopher Appendix A)
    if _top_ngram_char_fraction(lower_words, 2, total_word_chars) > 0.20:
        return False
    if _top_ngram_char_fraction(lower_words, 3, total_word_chars) > 0.18:
        return False
    if _top_ngram_char_fraction(lower_words, 4, total_word_chars) > 0.16:
        return False

    return True


def _resolve_quality_model_path(explicit_path: str | Path | None = None) -> Path | None:
    candidates: list[Path] = []
    if explicit_path is not None:
        candidates.append(Path(explicit_path))
    if env_val := os.environ.get("CS336_QUALITY_MODEL_PATH"):
        candidates.append(Path(env_val))
    candidates.extend(
        [
            get_shared_assets_path() / "classifiers" / "quality_classifier.bin",
            Path("/shared-data/classifiers/quality_classifier.bin"),
            Path("local-shared-data/classifiers/quality_classifier.bin"),
        ]
    )
    for path in candidates:
        if path.exists():
            return path
    return None


@lru_cache(maxsize=4)
def _load_quality_model(model_path: str) -> fasttext.FastText._FastText:
    return fasttext.load_model(model_path)


def _heuristic_quality_score(text: str) -> tuple[str, float]:
    """Deterministic fallback scorer when no trained fastText quality .bin is present."""
    if not text or not text.strip():
        return ("cc", 0.99)

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    words = _WORD_RE.findall(text)
    num_words = len(words)
    if num_words < 50 or not lines:
        return ("cc", 0.95)

    lower_text = text.lower()
    bp_hits = sum(1 for bp in _BOILERPLATE_SUBSTRINGS if bp in lower_text)
    term_punct_ratio = sum(1 for line in lines if _SENTENCE_END_RE.search(line)) / len(lines)
    avg_words_per_line = num_words / len(lines)
    gopher_ok = gopher_quality_filter(text)

    # Combine prose quality indicators into a smooth logit
    logit = 0.0
    logit += 1.5 if gopher_ok else -2.5
    logit += 2.0 * (term_punct_ratio - 0.5)
    logit += 1.0 if avg_words_per_line >= 15 else -1.5
    logit += 1.0 if num_words >= 200 else -1.0
    logit -= 1.5 * bp_hits

    prob_wiki = 1.0 / (1.0 + math.exp(-logit))
    if prob_wiki >= 0.5:
        return ("wiki", float(prob_wiki))
    return ("cc", float(1.0 - prob_wiki))


def classify_quality(
    text: str,
    model_path: str | Path | None = None,
    max_chars: int | None = 8000,
) -> tuple[str, float]:
    """Classify a document as high-quality ('wiki') or low-quality ('cc') with confidence.

    Uses a trained fastText model when available (via `model_path`, `CS336_QUALITY_MODEL_PATH`,
    or `classifiers/quality_classifier.bin`), falling back to a calibrated prose heuristic
    otherwise.
    """
    resolved = _resolve_quality_model_path(model_path)
    if resolved is None:
        return _heuristic_quality_score(text)

    cleaned = text[:max_chars] if max_chars is not None else text
    cleaned = " ".join(cleaned.splitlines()).strip()
    if not cleaned:
        return ("cc", 1.0)

    model = _load_quality_model(str(resolved))
    labels, scores = model.predict(cleaned, k=1)
    if not labels:
        return ("cc", 1.0)
    label = labels[0].replace("__label__", "")
    score = float(min(max(scores[0], 0.0), 1.0))
    return (label, score)


def score_positive_probability(
    text: str,
    model_path: str | Path,
    positive_label: str = "wiki",
    max_chars: int | None = 8000,
) -> float:
    """Return P(positive_label | text) in [0.0, 1.0] for a binary fastText model."""
    cleaned = text[:max_chars] if max_chars is not None else text
    cleaned = " ".join(cleaned.splitlines()).strip()
    if not cleaned:
        return 0.0

    model = _load_quality_model(str(model_path))
    labels, scores = model.predict(cleaned, k=2)
    target = f"__label__{positive_label}"
    for lbl, sc in zip(labels, scores):
        if lbl == target:
            return float(min(max(sc, 0.0), 1.0))
    return 0.0


def train_fasttext_quality_classifier(
    train_file: str | Path,
    output_model_path: str | Path,
    *,
    lr: float = 0.1,
    epoch: int = 5,
    word_ngrams: int = 2,
    dim: int = 64,
    min_count: int = 5,
    bucket: int = 2_000_000,
    thread: int | None = None,
) -> Path:
    """Train and save a supervised fastText quality/domain classifier."""
    out_path = Path(output_model_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kwargs = dict(
        input=str(train_file),
        lr=lr,
        epoch=epoch,
        wordNgrams=word_ngrams,
        dim=dim,
        minCount=min_count,
        bucket=bucket,
        loss="softmax",
    )
    if thread is not None:
        kwargs["thread"] = thread
    model = fasttext.train_supervised(**kwargs)
    model.save_model(str(out_path))
    return out_path
