"""Language identification utilities using fastText lid.176.bin."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import fasttext

from cs336_data.common import get_shared_assets_path

# Suppress fastText's noisy load_model warning when available.
if hasattr(fasttext.FastText, "eprint"):
    fasttext.FastText.eprint = lambda *args, **kwargs: None


@lru_cache(maxsize=32)
def _resolve_classifier_path_cached(
    filename: str,
    env_val: str,
    explicit_str: str,
) -> Path:
    """Cached classifier path resolution to avoid repeated NFS stat/realpath calls."""
    candidates: list[Path] = []
    if explicit_str:
        candidates.append(Path(explicit_str))
    if env_val:
        candidates.append(Path(env_val))
    candidates.extend(
        [
            get_shared_assets_path() / "classifiers" / filename,
            Path("/shared-data/classifiers") / filename,
            Path("local-shared-data/classifiers") / filename,
        ]
    )
    for path in candidates:
        if path.exists():
            return path
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"Could not locate classifier '{filename}'. Searched: {searched}. "
        f"Download it via `uv run scripts/download_data.py --offline-only` or set env var."
    )


def resolve_classifier_path(
    filename: str,
    env_var: str | None = None,
    explicit_path: str | Path | None = None,
) -> Path:
    """Resolve a classifier .bin path across explicit, env, shared, and local locations."""
    env_val = os.environ.get(env_var, "") if env_var else ""
    explicit_str = str(explicit_path) if explicit_path is not None else ""
    return _resolve_classifier_path_cached(filename, env_val, explicit_str)


@lru_cache(maxsize=4)
def _load_lid_model(model_path: str) -> fasttext.FastText._FastText:
    return fasttext.load_model(model_path)


def identify_language(
    text: str,
    model_path: str | Path | None = None,
    max_chars: int | None = None,
) -> tuple[str, float]:
    """Identify the primary language of a Unicode string.

    Returns:
        (language_code, confidence_score) where confidence_score is in [0.0, 1.0].
    """
    cleaned = text[:max_chars] if max_chars is not None else text
    cleaned = " ".join(cleaned.splitlines()).strip()
    if not cleaned:
        return ("unk", 0.0)

    resolved = resolve_classifier_path(
        "lid.176.bin",
        env_var="CS336_LID_MODEL_PATH",
        explicit_path=model_path,
    )
    model = _load_lid_model(str(resolved))
    labels, scores = model.predict(cleaned, k=1)
    if not labels:
        return ("unk", 0.0)

    lang = labels[0].replace("__label__", "")
    if lang.startswith("zh"):
        lang = "zh"
    score = float(min(max(scores[0], 0.0), 1.0))
    return (lang, score)


def is_english(
    text: str,
    threshold: float = 0.7,
    model_path: str | Path | None = None,
    max_chars: int | None = 4000,
) -> bool:
    """Return True if the text is classified as English with confidence >= threshold."""
    lang, score = identify_language(text, model_path=model_path, max_chars=max_chars)
    return lang == "en" and score >= threshold
