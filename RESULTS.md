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

**Caveats**
- FluidAudio ran with **default** streaming params; threshold tuning may improve its DER.
- Single-mic (SDM/Mix-Headset), 5 meetings. Expand to the full AMI test set for tighter numbers.

## Path B: pyannote-family diarization on the M1 GPU (Soniqo, MLX)

**Setup:** same 5 AMI meetings, same scoring (`der.py`, UEM + 0.25s collar). Engine: Soniqo
(`soniqo/speech-swift`)'s default `speech diarize` pipeline — pyannote segmentation (MLX) +
WeSpeaker embeddings (MLX) — i.e. the *pyannote family of models*, running natively on the M1
Pro GPU via MLX, not CoreML/ANE like FluidAudio's Sortformer.

| Meeting | Soniqo DER (collar) | Soniqo time |
|---------|---------------------:|------------:|
| ES2004a | 18.0% | 12.1 s |
| IS1009a | 23.6% |  9.5 s |
| ES2004d | 18.8% | 30.2 s |
| TS3003d | 24.8% | 34.0 s |
| EN2002a | 26.0% | 27.9 s |
| **Mean** | **22.2%** | **22.7 s** |

| | pyannote / GTX 1060 | Soniqo (pyannote-MLX) / M1 Pro | FluidAudio (Sortformer) / M1 Pro |
|---|---|---|---|
| Mean DER (collar) | **15.4%** | 22.2% | 34.6% |
| Mean time/meeting | 95.7 s | **22.7 s** | 38.6 s |

**Verdict: the conclusion does NOT flip, but it narrows — and Path B changes the Apple-Silicon
recommendation.** Soniqo's pyannote-MLX pipeline is **~1.4× less accurate than the 1060** (22.2%
vs 15.4%) but **~4.2× faster** (22.7s vs 95.7s). It does **not** match pyannote's own accuracy at
MLX speed — same model family, but the MLX segmentation/embedding weights and/or default
clustering threshold (0.715, tuned for the CoreML/Python originals) aren't reproducing 1060-level
DER on this Mac. Critically, though, Soniqo beats FluidAudio on **both axes** at once — **1.6×
more accurate (22.2% vs 34.6%) and 1.7× faster (22.7s vs 38.6s)** — so "pyannote family via MLX"
is strictly the better Apple-Silicon option over Sortformer/FluidAudio. For accuracy-critical
meeting minutes, the **1060 still wins**; if Apple Silicon is the only option, **use Soniqo, not
FluidAudio**.

**Caveats**
- Used Soniqo's default cluster threshold (0.715) and embedding engine (MLX); untuned. Given the
  gap to pyannote/1060 is smaller than FluidAudio's, threshold/engine tuning is the most promising
  lever for a future re-eval (`--embedding-engine coreml`, `--cluster-threshold`).
- `speech diarize` on ES2004a reported 8 distinct speaker labels vs AMI's ~4 real speakers —
  some over-segmentation/spurious speaker IDs, which the DER's confusion/false-alarm components
  (not reported here, see `bench/metrics/der.py` for the breakdown) would partly capture.
- Build note: `swift build` (SwiftPM CLI) **cannot** compile MLX's Metal shaders — mlx-swift's own
  README says so explicitly. Working binary had to be built via
  `xcodebuild build -scheme speech -configuration Release -destination 'platform=macOS'
  -skipPackagePluginValidation` (the last flag dodges an unrelated CudaBuild plugin validation
  failure), producing the binary + its `mlx-swift_Cmlx.bundle` (compiled metallib) together in
  Xcode's DerivedData. See `docs/HANDOFF.md` for the full resolved sequence.

## Transcription
Prior single-clip measurement (to be expanded into the full model×precision matrix with WER on
LibriSpeech): GTX 1060 int8 ≈ 1.4× faster than M1 Pro MLX fp16 for large-v3 ASR
(see `home-lab/docs/analysis/MAS-187-gpu-transcription-spike.md`).
