"""Diarization accuracy — DER + JER via pyannote.metrics. Linear MAS-202.

Report DER decomposed into missed / false-alarm / confusion, with and without the standard
0.25 s collar. Inputs: hypothesis RTTM + reference RTTM.
"""
from __future__ import annotations


def score(hypothesis_rttm: str, reference_rttm: str, collar: float = 0.25) -> dict:
    """Return {'der': float, 'jer': float, 'missed':..., 'false_alarm':..., 'confusion':...}."""
    from pyannote.metrics.diarization import DiarizationErrorRate  # noqa: F401
    raise NotImplementedError("DER/JER via pyannote.metrics — MAS-202")
