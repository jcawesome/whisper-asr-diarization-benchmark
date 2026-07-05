# Results

## Diarization: FluidAudio (Apple Silicon, Sortformer) vs pyannote (GTX 1060)

**Setup:** AMI test meetings, audio → 16 kHz mono. FluidAudio `process` (Sortformer, CoreML/ANE
on M1 Pro) vs pyannote `speaker-diarization-community-1` (on the GTX 1060). Both hypotheses
scored with the **same** `pyannote.metrics` DER (our `bench/metrics/der.py`) against the AMI
`only_words` reference, using the AMI **UEM + 0.25 s collar** (canonical protocol).

| Meeting | FluidAudio DER | pyannote DER | FluidAudio time | pyannote time |
|---------|---------------:|-------------:|----------------:|--------------:|
| ES2004a | 20.1% | 14.4% | 6.2 s | 56.4 s |
| IS1009a | 56.2% | 14.6% | 14.3 s | 45.1 s |
| ES2004d | 20.4% | 13.9% | 45.4 s | 119.8 s |
| TS3003d | 37.8% | 16.2% | 66.3 s | 141.2 s |
| EN2002a | 38.3% | 17.8% | 60.9 s | 116.1 s |
| **Mean** | **34.6%** | **15.4%** | **38.6 s** | **95.7 s** |

**Findings**
- **pyannote (1060) is ~2.2× more accurate** (15.4% vs 34.6% mean DER) and highly **consistent**
  (13.9–17.8%). Its 15.4% matches published AMI numbers → validates our scoring.
- **FluidAudio (M1) is ~2.5× faster** but pays a large, **inconsistent** accuracy cost
  (20–56% DER; IS1009a is a failure case for Sortformer's default config).
- This **vindicates the MAS-187 choice** of the 1060/pyannote pipeline where accuracy matters,
  and refines the MLX re-eval: the Apple-Silicon diarization path is *fast but less accurate*.

**Caveats / next**
- FluidAudio ran with **default** streaming params; threshold tuning may improve its DER.
- **Path B blocked, not abandoned:** `pyannote-segmentation-3.0-mlx` + WeSpeaker (Soniqo) would give
  *pyannote-family* models on the M1 GPU — the untested "accurate **and** fast on Apple Silicon"
  combination. The runner (`scripts/run_pathb_bench.py`) is built and ready; Soniqo's CLI is built
  and works, but this Mac lacks the Metal shader compiler needed at runtime (only Xcode Command
  Line Tools installed, not full Xcode.app — Soniqo's segmentation stage is hardcoded to MLX, no
  CoreML fallback). Installing Xcode via the App Store is in progress. See `docs/HANDOFF.md` for
  the exact 3-command sequence to finish this once Xcode lands.
- Single-mic (SDM/Mix-Headset), 5 meetings. Expand to the full AMI test set for tighter numbers.

## Transcription
Prior single-clip measurement (to be expanded into the full model×precision matrix with WER on
LibriSpeech): GTX 1060 int8 ≈ 1.4× faster than M1 Pro MLX fp16 for large-v3 ASR
(see `home-lab/docs/analysis/MAS-187-gpu-transcription-spike.md`).
