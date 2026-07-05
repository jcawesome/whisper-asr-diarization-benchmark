# Whisper ASR + Diarization Benchmark — CUDA vs Apple Silicon

Reproducible benchmark of **Whisper transcription + speaker diarization** across
**NVIDIA CUDA (GTX 1060)**, **Apple Silicon (M1 Pro, MLX/CoreML)**, and a **Mac CPU**
reference — measuring **speed, accuracy, power, and cost** on real ground-truth data.

> **The question:** for a homelab meeting-minutes pipeline, is the ASUS-vs-Mac gap
> *hardware* (CUDA vs Metal vs CPU) or *quantization* (fp16 vs int8 vs int4)? And what
> does each cost per hour of audio — vs a cloud API?

Results render to an HTML report (Quarto) intended as a blog post.

## Hardware under test

| Box | Compute | Role |
|-----|---------|------|
| ASUS (homelab) | NVIDIA GTX 1060 6GB (Pascal, int8-only) | CUDA pipeline, driven over SSH |
| Mac | Apple M1 Pro 16GB (MLX/Metal + CoreML) | MLX + CPU pipelines, orchestrator |

## What it measures

- **Speed** — RTF, per-stage timings, cold (model-load) vs warm, peak VRAM/RAM
- **Transcription accuracy** — WER + CER (`jiwer` + Whisper text normalizer)
- **Diarization accuracy** — DER + JER (`pyannote.metrics`)
- **Efficiency** — power (Wh) + dual cost: local electricity (TNB tariff) and cloud-API reference

## Pipelines

Both are *transcribe → (align) → diarize*; neither model does both.

| Stage | CUDA (ASUS) | MLX (Mac) | CPU (Mac, ref) |
|-------|-------------|-----------|----------------|
| Transcribe | faster-whisper (int8) | mlx-whisper (fp16/int4) | faster-whisper (int8) |
| Diarize | pyannote community-1 | **Swift sidecar** — Soniqo pyannote-MLX (B) + FluidAudio Sortformer (A) | pyannote (cpu) |

MLX diarization has **no turnkey Python** path → the harness shells out to a Swift sidecar
(see [SETUP.md](SETUP.md) and the design spec). FluidAudio also contributes **Parakeet TDT**
as a non-Whisper ASR data point.

## Quick start

```bash
make setup            # create venv + install (Mac orchestrator deps)
cp .env.example .env  # fill in HF token, SSH host, TNB rate, cloud pricing
make datasets         # fetch AMI + LibriSpeech subsets + YouTube clip → 16kHz mono + refs
make bench            # run the matrix → results/results.parquet
make report           # render report/benchmark.qmd → HTML (reads results.parquet only)
```

`make report` never re-runs compute — it reads `results/results.parquet`, so charts are
cheap to iterate.

## Layout

```
bench/
  datasets/   # fetch + normalize datasets, build references (txt + RTTM)
  runners/    # run_cuda (ssh→ASUS), run_mlx, run_cpu + common result schema
  metrics/    # WER/CER, DER/JER
  telemetry/  # power sampling + cost
config/matrix.yaml   # the experiment matrix (engines × models × precisions × datasets)
results/             # per-run JSON + results.parquet + manifests
report/benchmark.qmd # Quarto report → HTML
```

## Reproduce

Everything is pinned (`pyproject.toml`) and seeded (`config/matrix.yaml`, fixed dataset IDs,
fixed seeds, N=3 timing repeats). Cross-machine setup (NAS model registry, SSH, mounts) is in
[SETUP.md](SETUP.md).

## Status

Scaffold. Tracked in Linear project *ASR + Diarization Benchmark* (MAS-190…210).
Design spec: `home-lab/docs/superpowers/specs/2026-06-19-asr-diarization-benchmark-design.md`.

## License & attribution

**This repository's own code** (the `bench/` package, `scripts/`, docs, and results) is
licensed **MIT** — see [LICENSE](LICENSE). The MIT license covers *only* the original code
here, **not** the bundled dataset or the third-party tools described below.

### Bundled data

- **AMI Meeting Corpus** (`datasets/ami_public_1.6.2/`) — © the AMI Consortium, released under
  **Creative Commons Attribution 4.0 (CC BY 4.0)**. Redistributed here under that license; the
  original license text is preserved at `datasets/ami_public_1.6.2/LICENCE.txt`. Source and
  citation: <https://groups.inf.ed.ac.uk/ami/corpus/> (Carletta et al., *The AMI Meeting
  Corpus*). The distributed corpus files are unmodified. The `.rttm`/`.uem` reference files
  used for scoring come from `pyannote/AMI-diarization-setup` (Apache-2.0), fetched at setup
  time and **not** redistributed in this repo.

### Third-party tools & models (referenced/benchmarked — NOT redistributed here)

All of the following are invoked or measured by this benchmark; none of their source or model
weights are vendored into this public repo (they are fetched/built locally at setup time, and
their working copies are `.gitignore`d). Each remains under its own license:

| Project | Role | License |
|---|---|---|
| [whisperX](https://github.com/m-bain/whisperX) | ASR + alignment + diarization pipeline | BSD-2-Clause |
| [pyannote.audio](https://github.com/pyannote/pyannote-audio) | diarization models & metrics | MIT |
| `pyannote/speaker-diarization-community-1`, `pyannote/segmentation-3.0` | diarization model weights | gated HF models (accept terms on Hugging Face; not redistributed) |
| [FluidAudio](https://github.com/FluidInference/FluidAudio) | Apple-Silicon (Sortformer/CoreML) diarization | Apache-2.0 |
| [Soniqo `speech-swift`](https://github.com/soniqo/speech-swift) | pyannote-family diarization via MLX | Apache-2.0 |
| [MLX](https://github.com/ml-explore/mlx) / [mlx-swift](https://github.com/ml-explore/mlx-swift) / mlx-whisper | Apple-Silicon GPU compute | MIT |

Benchmark results reported here are our own measurements under a **uniform scoring protocol**
(the same `pyannote.metrics` DER for every engine) and may differ from each project's own
self-reported figures — see [RESULTS.md](RESULTS.md) and [docs/ARTICLE.md](docs/ARTICLE.md) for
why. Nothing here implies endorsement by, or affiliation with, any of these projects.
