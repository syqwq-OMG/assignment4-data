"""Harmful content (NSFW and toxic/hate speech) classification using Dolma fastText models."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import fasttext

from cs336_data.langid import resolve_classifier_path

if hasattr(fasttext.FastText, "eprint"):
    fasttext.FastText.eprint = lambda *args, **kwargs: None


@lru_cache(maxsize=4)
def _load_fasttext_model(model_path: str) -> fasttext.FastText._FastText:
    return fasttext.load_model(model_path)


def _predict_binary(
    text: str,
    model_filename: str,
    env_var: str,
    default_negative: str,
    model_path: str | Path | None = None,
    max_chars: int | None = None,
) -> tuple[str, float]:
    cleaned = text[:max_chars] if max_chars is not None else text
    cleaned = " ".join(cleaned.splitlines()).strip()
    if not cleaned:
        return (default_negative, 1.0)

    resolved = resolve_classifier_path(
        model_filename,
        env_var=env_var,
        explicit_path=model_path,
    )
    model = _load_fasttext_model(str(resolved))
    labels, scores = model.predict(cleaned, k=1)
    if not labels:
        return (default_negative, 1.0)
    label = labels[0].replace("__label__", "")
    score = float(min(max(scores[0], 0.0), 1.0))
    return (label, score)


def classify_nsfw(
    text: str,
    model_path: str | Path | None = None,
    max_chars: int | None = None,
) -> tuple[str, float]:
    """Classify text as 'nsfw' or 'non-nsfw' with confidence score."""
    return _predict_binary(
        text=text,
        model_filename="dolma_fasttext_nsfw_jigsaw_model.bin",
        env_var="CS336_NSFW_MODEL_PATH",
        default_negative="non-nsfw",
        model_path=model_path,
        max_chars=max_chars,
    )


def classify_toxic_speech(
    text: str,
    model_path: str | Path | None = None,
    max_chars: int | None = None,
) -> tuple[str, float]:
    """Classify text as 'toxic' or 'non-toxic' with confidence score."""
    return _predict_binary(
        text=text,
        model_filename="dolma_fasttext_hatespeech_jigsaw_model.bin",
        env_var="CS336_TOXIC_MODEL_PATH",
        default_negative="non-toxic",
        model_path=model_path,
        max_chars=max_chars,
    )
