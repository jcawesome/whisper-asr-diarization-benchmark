"""Mac MLX runner — mlx-whisper transcription + Path B diarization sidecar. Linear MAS-198.

Transcription: mlx-whisper on the M1 GPU (Metal), across model×precision.
Diarization (Path B): shell out to the Soniqo/speech-swift Swift sidecar
(pyannote-seg-3.0-mlx + WeSpeaker — model-matched to the CUDA baseline), parse RTTM.
(Path A / FluidAudio lives in run_fluidaudio.py — Linear MAS-210.)
"""
from __future__ import annotations

import json
import resource
import time
from pathlib import Path

from bench.runners.schema import RunResult, StageTimings

# (model, precision) -> mlx-community HF repo. Some repos may need adjusting on first run;
# large-v3/fp16 is confirmed. Unverified ones are flagged when a run 404s.
MLX_REPOS = {
    ("large-v3", "fp16"):        "mlx-community/whisper-large-v3-mlx",
    ("large-v3", "int4"):        "mlx-community/whisper-large-v3-mlx-4bit",
    ("large-v3", "int8"):        "mlx-community/whisper-large-v3-mlx-8bit",
    ("large-v3-turbo", "fp16"):  "mlx-community/whisper-large-v3-turbo",
    ("large-v3-turbo", "int4"):  "mlx-community/whisper-large-v3-turbo-q4",
    ("distil-large-v3", "fp16"): "mlx-community/distil-whisper-large-v3",
    ("small", "fp16"):           "mlx-community/whisper-small-mlx",
    ("small", "int4"):           "mlx-community/whisper-small-mlx-q4",
}


def _peak_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def _gpu_peak_mib() -> float:
    try:
        import mlx.core as mx
        return mx.get_peak_memory() / (1024 * 1024)
    except Exception:
        return 0.0


def transcribe(audio_file: str, model: str = "large-v3", precision: str = "fp16",
               dataset: str = "adhoc", clip_id: str = "clip", run_n: int = 1,
               out_dir: str = "results/raw", cold: bool = False) -> RunResult:
    """mlx-whisper transcription on the M1 GPU → RunResult (+ transcript.json)."""
    import mlx_whisper

    repo = MLX_REPOS.get((model, precision))
    if repo is None:
        raise ValueError(f"no MLX repo mapped for ({model}, {precision})")

    out = Path(out_dir) / f"mlx-{model}-{precision}-{dataset}-{clip_id}-{run_n}"
    out.mkdir(parents=True, exist_ok=True)

    t = time.time()
    r = mlx_whisper.transcribe(audio_file, path_or_hf_repo=repo, language="en")
    wall = time.time() - t

    # duration from segments (mlx-whisper doesn't return audio length directly)
    audio_seconds = r["segments"][-1]["end"] if r.get("segments") else 0.0
    (out / "transcript.json").write_text(json.dumps(r, default=str, indent=2))
    (out / "text.txt").write_text(r.get("text", "").strip())

    rr = RunResult(
        engine="mlx", stage="transcription", model=model, precision=precision,
        dataset=dataset, clip_id=clip_id, run_n=run_n,
        audio_seconds=audio_seconds, wall_clock=wall,
        rtf=(wall / audio_seconds if audio_seconds else 0.0),
        cold=cold, timings=StageTimings(transcribe=wall),
        peak_mem_mib=max(_peak_mib(), _gpu_peak_mib()),
        hypothesis_path=str(out / "transcript.json"),
    )
    (out / "result.json").write_text(rr.to_json())
    return rr


def diarize_sidecar_path_b(audio_file: str, dataset: str, clip_id: str, run_n: int) -> RunResult:
    """Path B: subprocess → Soniqo Swift sidecar → RTTM. TODO(MAS-198): invoke + parse."""
    raise NotImplementedError("Soniqo/speech-swift sidecar — see SETUP.md §4")


if __name__ == "__main__":
    import sys
    clip = sys.argv[1] if len(sys.argv) > 1 else "/Users/mac/whisperx-eval/audio/smoke_test.wav"
    model = sys.argv[2] if len(sys.argv) > 2 else "large-v3"
    precision = sys.argv[3] if len(sys.argv) > 3 else "fp16"
    r = transcribe(clip, model=model, precision=precision, clip_id="smoke_test")
    print(f"\nMLX {model}/{precision}: RTF={r.rtf:.3f}  wall={r.wall_clock:.1f}s  "
          f"peak={r.peak_mem_mib:.0f}MiB  audio={r.audio_seconds:.0f}s")
