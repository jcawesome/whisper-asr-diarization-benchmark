"""Mac CPU reference runner — whisperX large-v3 int8 + pyannote (cpu). Linear MAS-199.

Seeded from ~/whisperx-eval/run_whisperx.py. Adapts that pipeline to emit a RunResult
(common schema) instead of printing, so it joins the same results.parquet as the other engines.
"""
from __future__ import annotations

import os
import time
import resource

from bench.runners.schema import RunResult, StageTimings


def _peak_mib() -> float:
    # macOS ru_maxrss is in bytes
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def transcribe_and_diarize(audio_file: str, model: str, precision: str,
                           dataset: str, clip_id: str, run_n: int) -> RunResult:
    """Run the full CPU pipeline on one clip and return a RunResult.

    TODO(MAS-199): port the staged pipeline from the seed:
      load_model(model, device="cpu", compute_type=precision)
      → transcribe → align (wav2vec2 cpu) → diarize (pyannote community-1 cpu)
    Capture per-stage timings, peak RSS, write transcript.json + .rttm hypotheses.
    """
    import whisperx  # noqa: F401  (heavy import; only when actually running)

    t0 = time.time()
    timings = StageTimings()
    # ... staged calls fill `timings` ...
    audio_seconds = 0.0  # len(audio)/16000
    wall = time.time() - t0

    return RunResult(
        engine="cpu", stage="transcription+diarization", model=model, precision=precision,
        dataset=dataset, clip_id=clip_id, run_n=run_n,
        audio_seconds=audio_seconds, wall_clock=wall,
        rtf=(wall / audio_seconds if audio_seconds else 0.0),
        timings=timings, peak_mem_mib=_peak_mib(),
    )


def load_hf_token() -> str:
    path = os.path.expanduser("~/.config/whisperx-eval/.env")
    for line in open(path):
        if line.startswith("HF_TOKEN="):
            return line.strip().split("=", 1)[1]
    raise ValueError("HF_TOKEN not found")
