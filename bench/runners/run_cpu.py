"""Mac CPU reference runner — whisperX large-v3 int8 + pyannote (cpu). Linear MAS-199.

Seeded from ~/whisperx-eval/run_whisperx.py. Runs the staged pipeline
(load → transcribe → align → diarize) and emits a RunResult (common schema) plus a
transcript.json + hypothesis .rttm, so it joins the same results.parquet as every engine.
"""
from __future__ import annotations

import json
import os
import resource
import time
from pathlib import Path

from bench.runners.schema import RunResult, StageTimings


def _peak_mib() -> float:
    # macOS ru_maxrss is in bytes
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def load_hf_token() -> str:
    for path in ("~/.config/whisperx-eval/.env", "~/.config/watch/.env"):
        p = os.path.expanduser(path)
        if os.path.exists(p):
            for line in open(p):
                if line.startswith("HF_TOKEN="):
                    return line.strip().split("=", 1)[1]
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok
    raise ValueError("HF_TOKEN not found (env or ~/.config/whisperx-eval/.env)")


def _write_rttm(diarize_segments, clip_id: str, out_path: Path) -> None:
    """Write pyannote-style RTTM from whisperX diarize_segments (a DataFrame)."""
    with open(out_path, "w") as f:
        for _, row in diarize_segments.iterrows():
            start, dur = float(row["start"]), float(row["end"]) - float(row["start"])
            spk = row.get("speaker", "SPK")
            f.write(f"SPEAKER {clip_id} 1 {start:.3f} {dur:.3f} <NA> <NA> {spk} <NA> <NA>\n")


def run(audio_file: str, model: str = "large-v3", precision: str = "int8",
        dataset: str = "adhoc", clip_id: str = "clip", run_n: int = 1,
        out_dir: str = "results/raw", cold: bool = False) -> RunResult:
    """Full CPU pipeline on one clip → RunResult (+ transcript.json + .rttm)."""
    import torch
    import whisperx
    from whisperx.diarize import DiarizationPipeline

    out = Path(out_dir) / f"cpu-{model}-{precision}-{dataset}-{clip_id}-{run_n}"
    out.mkdir(parents=True, exist_ok=True)
    timings = StageTimings()
    t_all = time.time()

    t = time.time()
    asr = whisperx.load_model(model, device="cpu", compute_type=precision, language="en")
    timings.load = time.time() - t

    audio = whisperx.load_audio(audio_file)
    audio_seconds = len(audio) / 16000  # whisperX resamples to 16kHz

    t = time.time()
    result = asr.transcribe(audio, batch_size=8)
    timings.transcribe = time.time() - t

    t = time.time()
    model_a, meta = whisperx.load_align_model(language_code=result["language"], device="cpu")
    result = whisperx.align(result["segments"], model_a, meta, audio, "cpu",
                            return_char_alignments=False)
    timings.align = time.time() - t

    t = time.time()
    diarizer = DiarizationPipeline(model_name="pyannote/speaker-diarization-community-1",
                                   token=load_hf_token(), device=torch.device("cpu"))
    diarize_segments = diarizer(audio)
    result = whisperx.assign_word_speakers(diarize_segments, result)
    timings.diarize = time.time() - t

    wall = time.time() - t_all

    # hypotheses
    (out / "transcript.json").write_text(json.dumps(result, default=str, indent=2))
    _write_rttm(diarize_segments, clip_id, out / "hypothesis.rttm")

    rr = RunResult(
        engine="cpu", stage="transcription+diarization", model=model, precision=precision,
        dataset=dataset, clip_id=clip_id, run_n=run_n,
        audio_seconds=audio_seconds, wall_clock=wall,
        rtf=(wall / audio_seconds if audio_seconds else 0.0),
        cold=cold, timings=timings, peak_mem_mib=_peak_mib(),
        hypothesis_path=str(out / "transcript.json"),
    )
    (out / "result.json").write_text(rr.to_json())
    return rr


if __name__ == "__main__":
    import sys
    clip = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
        "~/Documents/Projects/personal/meeting-minutes-ai/samples/real_test_5min.wav")
    r = run(clip, dataset="adhoc", clip_id="real_test_5min")
    print(f"\nRTF={r.rtf:.3f}  wall={r.wall_clock:.1f}s  peak={r.peak_mem_mib:.0f}MiB")
    print(f"timings: load={r.timings.load:.1f} transcribe={r.timings.transcribe:.1f} "
          f"align={r.timings.align:.1f} diarize={r.timings.diarize:.1f}")
