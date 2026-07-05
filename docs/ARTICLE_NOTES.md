# Article notes — "Can a Mac beat a GPU at speaker diarization?"

Source material for a future blog post. Data tables live in [`../RESULTS.md`](../RESULTS.md);
raw results in `results/*.parquet`. Written 2026-07-05.

## The hook

A homelab meeting-minutes pipeline needs to transcribe **and** diarize (label *who spoke when*).
Conventional wisdom from an earlier spike (MAS-187): the old **GTX 1060** beats the **M1 Pro Mac**,
mostly because diarization was the bottleneck and the Mac had no GPU-accelerated path. Then MLX /
CoreML diarization shipped for Apple Silicon (Jan 2026). Does it flip the result? We measured.

**Headline:** *Apple Silicon can now diarize blazingly fast — and picking the right model family
gets it a lot closer to GPU accuracy. But the humble GTX 1060 still wins where it counts.*

## The setup (methodology — emphasize rigor)

- **Contenders:** FluidAudio (Sortformer, CoreML/ANE on **M1 Pro**) vs
  `pyannote/speaker-diarization-community-1` (PyTorch/CUDA on **GTX 1060**) vs Soniqo
  (pyannote segmentation + WeSpeaker, MLX on **M1 Pro** — the *pyannote family*, native to
  Apple Silicon, aka "Path B").
- **Data:** 5 AMI test meetings (real multi-speaker meetings), 16 kHz mono.
- **Ground truth:** canonical AMI `only_words` references + **UEM evaluation regions + 0.25 s collar** — the standard protocol.
- **Fair scoring:** ALL THREE engines scored by the **same** `pyannote.metrics` DER. This is the crux.

## The findings

### 1. The three-way tradeoff (the main result)
| | pyannote / GTX 1060 | Soniqo (pyannote-MLX) / M1 Pro | FluidAudio (Sortformer) / M1 Pro |
|---|---|---|---|
| Mean DER (lower = better) | **15.4%** | 22.2% | 34.6% |
| Mean time / meeting | 96 s | **23 s (~4.2× faster than 1060)** | 39 s |

Three findings, not one:
- **The 1060 still wins on accuracy** — 15.4% DER, and remarkably consistent (14–18% range).
  For minutes where mislabeling the speaker corrupts the record, that's still the right call.
- **Model family matters more than hardware.** Both Apple-Silicon contenders run on the *same
  M1 Pro*, but Soniqo (pyannote's own models, via MLX) is **1.6× more accurate AND 1.7× faster**
  than FluidAudio (Sortformer) — beating it on both axes simultaneously. If you're stuck on Apple
  Silicon, the model you pick matters more than the hardware you're running it on.
- **Path B doesn't flip the verdict, but it reframes it.** Running pyannote's *own* segmentation
  + embedding models on the M1 GPU narrows the accuracy gap from 2.2× to 1.4× while still being
  ~4× faster — real progress, not a wash. It just isn't parity: same model family, different
  runtime (MLX vs PyTorch/CUDA) and untuned defaults (cluster threshold 0.715 carried over
  as-is) still leave real accuracy on the table for the GPU.

### 2. The cautionary tale (the most shareable bit)
FluidAudio's **own** benchmark reported **15.1% DER** on ES2004a. Scored uniformly against the same
reference, we got **20–25%**. The gap wasn't a bug — it's a *more forgiving internal protocol*.
**Lesson: never trust a tool's self-reported metric; re-score everything yourself, identically.**
This single point may be the most useful takeaway for practitioners.

### 3. Validation that our numbers are real
pyannote's 15.4% matches its published AMI figures — so the harness scores correctly, and the
FluidAudio number isn't us holding it wrong.

### 4. Transcription (context, from MAS-187, to expand)
On ASR, the 1060 (int8) was ~1.4× faster than M1 Pro MLX (fp16) for large-v3 — and MLX-Whisper
does no diarization at all. Full transcription matrix (models × precisions × WER on LibriSpeech)
is the next expansion.

## Caveats to state honestly in the post
- FluidAudio ran at **default** streaming params; threshold tuning may narrow the accuracy gap.
- Single-distant-mic (Mix-Headset), 5 meetings — directionally strong, not a full leaderboard.
- **Path B (Soniqo, pyannote-MLX) also ran with untuned defaults** — MLX embedding engine,
  cluster threshold 0.715 (the CoreML/Python original's value, not re-tuned for MLX). Given the
  gap to the 1060 (1.4×) is already smaller than FluidAudio's (2.2×), tuning is the most promising
  next lever, and it's plausible it narrows further with work — but as measured, it does not
  reach pyannote/1060 parity.
- One Soniqo meeting (ES2004a) reported 8 distinct speaker IDs vs AMI's ~4 real speakers — some
  over-segmentation, likely contributing to its DER via confusion/false-alarm.
- **Fun/telling footnote:** getting Path B running required installing full Xcode (not just
  Command Line Tools) *and* Apple's separately-downloadable Metal Toolchain component, *and*
  discovering that `swift build` (the standard SwiftPM CLI) cannot compile MLX's Metal shaders at
  all — only `xcodebuild` can. Even on Apple's own hardware, using Apple's own GPU acceleration
  framework from the command line has real friction. Might be worth a paragraph on its own.

## Suggested article arc
1. The question + why a homelabber cares (local meeting minutes, privacy, old hardware).
2. "Everyone says Apple Silicon is a beast now" → the naive fast-RTF number (162× real-time!).
3. The twist: measure accuracy properly → it's mediocre + erratic (FluidAudio/Sortformer).
4. The cautionary tale (self-reported vs uniform scoring).
5. The sequel: does using pyannote's *own* models on the M1 GPU (Path B / Soniqo) close the gap?
   Partially — beats FluidAudio outright, narrows the gap to the 1060 from 2.2× to 1.4×, stays
   ~4× faster — but doesn't reach parity. Model family beats hardware; hardware still isn't destiny.
6. Verdict + nuance (fast ≠ good, but *which* fast-model you pick on Apple Silicon matters a lot;
   the 1060 endures for now) + the friction-of-building-Path-B aside.

## Provenance
Repo: `whisper-asr-diarization-benchmark` · Design spec + MAS-187:
`home-lab/docs/analysis/MAS-187-gpu-transcription-spike.md`,
`home-lab/docs/superpowers/specs/2026-06-19-asr-diarization-benchmark-design.md` · Linear MAS-190..210.
