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

## License

MIT — see [LICENSE](LICENSE).
