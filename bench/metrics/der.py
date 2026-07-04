"""Diarization accuracy — DER + JER via pyannote.metrics. Linear MAS-202.

Inputs: hypothesis RTTM + reference RTTM. DER decomposed into missed / false-alarm /
confusion, reported with and without the standard 0.25 s collar.
"""
from __future__ import annotations

from pyannote.core import Annotation, Segment
from pyannote.database.util import load_rttm
from pyannote.metrics.diarization import DiarizationErrorRate, JaccardErrorRate


def _first(rttm_path: str) -> Annotation:
    ann = load_rttm(rttm_path)
    # load_rttm returns {uri: Annotation}; take the single entry
    return next(iter(ann.values()))


def score(hypothesis_rttm: str, reference_rttm: str, collar: float = 0.25) -> dict:
    """Return DER/JER (+ components) with and without collar."""
    ref, hyp = _first(reference_rttm), _first(hypothesis_rttm)
    out = {}
    for tag, c in (("", 0.0), ("_collar", collar)):
        der = DiarizationErrorRate(collar=c, skip_overlap=False)
        val = der(ref, hyp, detailed=True)
        total = val["total"] or 1.0
        out[f"der{tag}"] = float(val["diarization error rate"])
        out[f"missed{tag}"] = float(val["missed detection"]) / total
        out[f"false_alarm{tag}"] = float(val["false alarm"]) / total
        out[f"confusion{tag}"] = float(val["confusion"]) / total
    out["jer"] = float(JaccardErrorRate()(ref, hyp))
    return out
