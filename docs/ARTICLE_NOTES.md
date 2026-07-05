# Article notes — "Can a Mac beat a GPU at speaker diarization?"

Source material for a future blog post. Data tables live in [`../RESULTS.md`](../RESULTS.md);
raw results in `results/*.parquet`. Written 2026-07-05.

## The hook

A homelab meeting-minutes pipeline needs to transcribe **and** diarize (label *who spoke when*).
Conventional wisdom from an earlier spike (MAS-187): the old **GTX 1060** beats the **M1 Pro Mac**,
mostly because diarization was the bottleneck and the Mac had no GPU-accelerated path. Then MLX /
CoreML diarization shipped for Apple Silicon (Jan 2026). Does it flip the result? We measured.

**Headline:** *Apple Silicon can now diarize blazingly fast — but not yet accurately. The humble
GTX 1060 still wins where it counts.*

## The setup (methodology — emphasize rigor)

- **Contenders:** FluidAudio (Sortformer, CoreML/ANE on **M1 Pro**) vs `pyannote/speaker-diarization-community-1` (PyTorch/CUDA on **GTX 1060**).
- **Data:** 5 AMI test meetings (real multi-speaker meetings), 16 kHz mono.
- **Ground truth:** canonical AMI `only_words` references + **UEM evaluation regions + 0.25 s collar** — the standard protocol.
- **Fair scoring:** BOTH engines scored by the **same** `pyannote.metrics` DER. This is the crux.

## The findings

### 1. The tradeoff (the main result)
| | pyannote / GTX 1060 | FluidAudio / M1 Pro |
|---|---|---|
| Mean DER (lower = better) | **15.4%** | 34.6% |
| DER range | 14–18% (consistent) | 20–56% (erratic) |
| Mean time / meeting | 96 s | **39 s (~2.5× faster)** |

pyannote is **~2.2× more accurate and far more consistent**; FluidAudio is **~2.5× faster** but
its accuracy swings wildly (one meeting, IS1009a, hit **56% DER** — a near-failure). For minutes
where mislabeling the speaker corrupts the record, accuracy wins → the **1060 is the right call**.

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
- **The most important untested cell:** **Path B** — `pyannote-segmentation-3.0-mlx` + WeSpeaker
  (via Soniqo) runs the *pyannote family* on the M1 GPU. That's the real "accurate **and** fast on
  Apple Silicon" question. FluidAudio uses Sortformer (a different model), so it can't answer it.
  **If Path B lands near pyannote's DER at MLX speed, the conclusion flips — that's the sequel.**
  Status: **blocked, not abandoned** — the runner is built and Soniqo's CLI works, but this Mac
  needs full Xcode installed (Metal shader compiler for MLX JIT) before it can execute; a one-shot
  script (`scripts/run_pathb_bench.py`) is ready to go the moment that's resolved (see HANDOFF.md).
  This gap itself might be worth a footnote in the post — "even the Mac's own toolchain assumes you
  have the multi-GB IDE installed, not just the CLI tools."

## Suggested article arc
1. The question + why a homelabber cares (local meeting minutes, privacy, old hardware).
2. "Everyone says Apple Silicon is a beast now" → the naive fast-RTF number (162× real-time!).
3. The twist: measure accuracy properly → it's mediocre + erratic.
4. The cautionary tale (self-reported vs uniform scoring).
5. Verdict + nuance (fast ≠ good; the 1060 endures) + the Path-B cliffhanger.

## Provenance
Repo: `whisper-asr-diarization-benchmark` · Design spec + MAS-187:
`home-lab/docs/analysis/MAS-187-gpu-transcription-spike.md`,
`home-lab/docs/superpowers/specs/2026-06-19-asr-diarization-benchmark-design.md` · Linear MAS-190..210.
