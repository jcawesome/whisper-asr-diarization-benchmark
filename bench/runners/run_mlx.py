"""Mac MLX runner — mlx-whisper transcription + Path B diarization sidecar. Linear MAS-198.

Transcription: mlx-whisper (large-v3 / turbo / distil / small @ fp16/int4/int8) on the M1 GPU.
Diarization (Path B): shell out to the Soniqo/speech-swift Swift sidecar
(pyannote-seg-3.0-mlx + WeSpeaker — model-matched to the CUDA baseline), parse its RTTM/JSON.
(Path A / FluidAudio lives in run_fluidaudio.py — Linear MAS-210.)
"""
from __future__ import annotations

import time

from bench.runners.schema import RunResult, StageTimings


def transcribe(audio_file: str, model: str, precision: str,
               dataset: str, clip_id: str, run_n: int) -> RunResult:
    """mlx-whisper transcription. TODO(MAS-198): map precision→model repo, time it, write hyp."""
    import mlx_whisper  # noqa: F401

    t0 = time.time()
    # r = mlx_whisper.transcribe(audio_file, path_or_hf_repo=<repo for (model,precision)>, language="en")
    wall = time.time() - t0
    return RunResult(
        engine="mlx", stage="transcription", model=model, precision=precision,
        dataset=dataset, clip_id=clip_id, run_n=run_n, wall_clock=wall,
        timings=StageTimings(transcribe=wall),
    )


def diarize_sidecar_path_b(audio_file: str, dataset: str, clip_id: str, run_n: int) -> RunResult:
    """Path B: subprocess → Soniqo Swift sidecar → RTTM. TODO(MAS-198): invoke + parse."""
    raise NotImplementedError("Soniqo/speech-swift sidecar — see SETUP.md §4")
