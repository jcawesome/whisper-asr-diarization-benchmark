"""Transcription accuracy — WER + CER via jiwer + Whisper normalizer. Linear MAS-201.

Normalize both hypothesis and reference with the Whisper EnglishTextNormalizer before scoring
so punctuation/casing don't distort WER.
"""
from __future__ import annotations


def score(hypothesis: str, reference: str) -> dict:
    """Return {'wer': float, 'cer': float}. TODO(MAS-201)."""
    import jiwer  # noqa: F401
    # from whisper.normalizers import EnglishTextNormalizer
    raise NotImplementedError("WER/CER with Whisper normalizer — MAS-201")
