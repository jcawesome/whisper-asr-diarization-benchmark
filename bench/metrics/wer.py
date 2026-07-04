"""Transcription accuracy — WER + CER via jiwer. Linear MAS-201.

Normalizes hypothesis + reference before scoring so casing/punctuation don't distort WER.
Uses a Whisper-style normalization (lowercase, strip punctuation, collapse whitespace) via
jiwer transforms. (A full Whisper EnglishTextNormalizer can be swapped in via the
`whisper_normalizer` package if we want exact parity with OpenAI's eval.)
"""
from __future__ import annotations

import jiwer

_NORM = jiwer.Compose([
    jiwer.ToLowerCase(),
    jiwer.RemovePunctuation(),
    jiwer.RemoveMultipleSpaces(),
    jiwer.Strip(),
    jiwer.ReduceToListOfListOfWords(),
])

_NORM_CER = jiwer.Compose([
    jiwer.ToLowerCase(),
    jiwer.RemovePunctuation(),
    jiwer.RemoveMultipleSpaces(),
    jiwer.Strip(),
    jiwer.ReduceToListOfListOfChars(),
])


def score(hypothesis: str, reference: str) -> dict:
    """Return {'wer': float, 'cer': float} over normalized text."""
    wer = jiwer.wer(reference, hypothesis,
                    reference_transform=_NORM, hypothesis_transform=_NORM)
    cer = jiwer.cer(reference, hypothesis,
                    reference_transform=_NORM_CER, hypothesis_transform=_NORM_CER)
    return {"wer": float(wer), "cer": float(cer)}
