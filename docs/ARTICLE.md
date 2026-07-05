# I Assumed My Mac's GPU Beat My Old Graphics Card at AI. I Was Wrong — Here's Why.

*A homelab benchmark on speaker diarization — the "who spoke when" problem that trips up every
meeting-transcription tool — using real meeting recordings, uniform scoring, and zero vibes.*

---

Everyone will tell you Apple Silicon has made dedicated GPUs obsolete for local AI. I believed
it too — until I needed my homelab to actually transcribe *and* diarize a meeting (label which
of four people said what, not just what was said), and the "obviously superior" M1 Pro got
beaten by a GTX 1060 I've been meaning to retire since 2016.

So I ran the numbers properly. Three engines, five real multi-speaker meetings, one identical
scoring method for all of them. Here's what actually happened — including a twist that nearly
closed the gap entirely.

## The setup

**The task:** speaker diarization — given an audio recording, figure out *who spoke when*.
It's the unglamorous, compute-heavy half of any "AI meeting minutes" pipeline, and it's usually
the bottleneck (in my pipeline, diarization eats ~67% of total processing time).

**The contenders:**
- **pyannote** (`speaker-diarization-community-1`) on a **GTX 1060** — old hardware, but a
  proven, industry-standard model, running on CUDA.
- **FluidAudio** (Sortformer) on an **M1 Pro** — Apple Silicon's CoreML/Neural-Engine native
  diarization path, a different model architecture entirely.
- **Soniqo** (pyannote's *own* segmentation + embedding models, ported to **MLX**) on the same
  **M1 Pro** — the pyannote family, but running natively on the Mac's GPU.

**The data:** five real AMI Meeting Corpus recordings — actual multi-person meetings, not toy
clips — scored against the canonical reference transcripts using the standard evaluation
protocol (UEM regions + 0.25s collar). Every engine scored with the **exact same** scorer, so
no one's home turf gives them an unfair edge.

That last point matters more than it sounds. Here's why.

## The cautionary tale hiding in plain sight

FluidAudio's own published benchmark reports **15.1% DER** on one of these meetings. I scored
the *identical* output with a uniform, standard scorer and got **20.1%**. Same audio, same
model, same result file — different number, because the "official" number used a more forgiving
internal protocol.

**The lesson: never trust a tool's self-reported accuracy metric.** Re-score everything yourself,
identically, or you're comparing apples to a very generous definition of oranges. This single
finding is arguably more useful to any practitioner than the entire rest of this post.

## Finding #1: Apple Silicon is fast. It is not (yet) accurate.

| | pyannote / GTX 1060 | FluidAudio / M1 Pro |
|---|---:|---:|
| Mean DER (lower = better) | **15.4%** | 34.6% |
| Consistency | 14–18% (tight) | 20–56% (wild) |
| Time per meeting | 96s | **39s** |

The 1060 is **2.2x more accurate** and remarkably consistent. FluidAudio is **2.5x faster**, but
one meeting hit 56% DER — functionally a failure for anything you'd actually hand to a human. If
mislabeling who-said-what corrupts your meeting record, speed doesn't matter. **The old GPU
wins, decisively, on the metric that actually counts.**

## Finding #2: the sequel — does the *model*, not the *chip*, matter more?

Here's the obvious objection: FluidAudio uses Sortformer, a completely different model from
pyannote. Maybe Apple Silicon isn't the problem — maybe Sortformer is. What if you ran
**pyannote's own models**, natively, on the Mac GPU?

That required building a Swift toolkit called Soniqo from source — which turned into its own
small saga (full Xcode install, a separately-downloaded Metal shader compiler, and the
discovery that the standard Swift build tool literally cannot compile GPU shaders at all — only
Apple's IDE build system can). Worth it for the answer:

| | pyannote / GTX 1060 | **Soniqo (pyannote-MLX) / M1 Pro** | FluidAudio / M1 Pro |
|---|---:|---:|---:|
| Mean DER | 15.4% | **22.2%** | 34.6% |
| Time per meeting | 96s | **23s** | 39s |

**Same hardware as FluidAudio. Same model family as the 1060. And it beats FluidAudio outright —
1.6x more accurate *and* 1.7x faster, on the identical M1 Pro chip.**

That's the real finding: **the model you choose matters more than which Apple Silicon chip
you're running it on.** If you're stuck on a Mac and someone hands you a diarization model,
"it runs on Apple Silicon" tells you almost nothing about whether it's any good — you have to
ask *which* model.

## So does the verdict flip?

Almost, but no. Running pyannote's own models on the M1 GPU narrows the accuracy gap to the
1060 from **2.2x down to 1.4x**, while staying **~4x faster**. That's real, measurable progress
— not a wash. But it stops short of parity: same model family, MLX runtime instead of
PyTorch/CUDA, and untuned defaults (I used the out-of-the-box clustering threshold) still leave
accuracy on the table for the GPU path.

## The takeaway

Three practical conclusions, in order of how much they surprised me:

1. **A tool's self-reported metric is marketing, not measurement.** Score everything yourself,
   the same way, every time.
2. **On Apple Silicon, which model you run matters more than the fact that it's Apple Silicon.**
   Two "M1 Pro diarization" solutions differed by 1.6x in accuracy *and* 1.7x in speed from each
   other — the chip was constant, the model wasn't.
3. **The humble, six-year-old GTX 1060 is still the most accurate option on the table** — for
   now. The gap to Apple Silicon is closing faster than I expected, and I'd bet real money it's
   gone within a generation or two of MLX tooling maturity. I'm not retiring the 1060 yet. I'm
   also not betting against the Mac long-term.

If you're building a local AI pipeline and defaulting to "just use whatever GPU is newest" or
"just use whatever's fastest" — pressure-test that assumption with your own numbers. The
answer is rarely as clean as either side of that argument wants it to be.

---

*Full methodology, raw results, and the complete "getting Soniqo to build at all" saga are
public in the benchmark repo:
<https://github.com/jcawesome/whisper-asr-diarization-benchmark> — reproduce it, or push the MLX
side further (I have some ideas on threshold tuning that I didn't get to). What's your
experience been running local AI workloads on Apple Silicon vs. older dedicated GPUs? Curious
if this tracks with what others are seeing.*
