"""Common result schema — the shared contract every runner writes (Linear MAS-200).

One `RunResult` per (engine, model, precision, stage, dataset, clip_id, run_n).
Runners emit these as JSON; the CLI aggregates them into results/results.parquet.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional
import json
import platform


@dataclass
class StageTimings:
    load: float = 0.0          # model load (warm: ~0; cold: includes registry read)
    transcribe: float = 0.0
    align: float = 0.0
    diarize: float = 0.0


@dataclass
class RunManifest:
    """Provenance so any row is reproducible."""
    git_sha: str = ""
    seed: int = 0
    hardware: str = ""                 # e.g. "M1 Pro 16GB" / "GTX 1060 6GB"
    os: str = field(default_factory=lambda: platform.platform())
    package_versions: dict = field(default_factory=dict)
    net_link: str = "unknown"          # wifi | wired | n/a  (Mac WiFi until iDock C20)


@dataclass
class RunResult:
    # --- identity keys (pivotable) ---
    engine: str                        # cuda | mlx | cpu | fluidaudio | mlx_a | mlx_b | ...
    stage: str                         # transcription | diarization
    model: str                         # large-v3 | distil-large-v3 | parakeet-tdt | pyannote-...
    precision: str                     # int8 | fp16 | int4 | coreml | ...
    dataset: str                       # ami_subset | librispeech_testclean | youtube_clip
    clip_id: str
    run_n: int                         # which timing repeat
    # --- speed ---
    audio_seconds: float = 0.0
    wall_clock: float = 0.0
    rtf: float = 0.0
    cold: bool = False                 # cold (model-load measured) vs warm
    timings: StageTimings = field(default_factory=StageTimings)
    peak_mem_mib: float = 0.0          # peak RSS (mac) or peak VRAM (asus)
    # --- efficiency ---
    energy_wh: float = 0.0
    avg_power_w: float = 0.0
    # --- accuracy (filled by metrics pass; null until scored) ---
    wer: Optional[float] = None
    cer: Optional[float] = None
    der: Optional[float] = None
    jer: Optional[float] = None
    # --- outputs + provenance ---
    hypothesis_path: str = ""          # transcript.json or .rttm
    manifest: RunManifest = field(default_factory=RunManifest)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)
