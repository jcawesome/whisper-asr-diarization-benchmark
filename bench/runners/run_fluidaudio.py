"""FluidAudio runner — Path A diarization (Sortformer) + Parakeet ASR. Linear MAS-210.

Swift sidecar: `swift run fluidaudio <cmd> <audio.wav>` → parse RTTM/JSON. CoreML/Metal.
Contributes the "fastest Apple-Silicon diarization" data point (claims ~0.017 RTF on M1) and
a non-Whisper ASR (Parakeet TDT). Flag model-divergence from the Whisper+pyannote baseline.
Keep .build/ local (not on the NAS); store CoreML bundles in COREML_MODEL_DIR.
"""
from __future__ import annotations

from bench.runners.schema import RunResult  # noqa: F401


def diarize(audio_file: str, dataset: str, clip_id: str, run_n: int) -> "RunResult":
    raise NotImplementedError("FluidAudio Sortformer sidecar — see SETUP.md §4")


def transcribe_parakeet(audio_file: str, dataset: str, clip_id: str, run_n: int) -> "RunResult":
    raise NotImplementedError("FluidAudio Parakeet ASR sidecar — see SETUP.md §4")
