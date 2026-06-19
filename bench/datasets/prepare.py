"""Dataset prep — fetch + normalize to 16kHz mono WAV + build references. Linear MAS-194/195/196.

  ami_subset            multi-speaker meetings → transcript (txt) + RTTM   [WER + DER]
  librispeech_testclean clean single-speaker  → transcript (txt)           [WER]
  youtube_clip          yt-dlp + human captions → transcript (txt)         [WER, qual. diar]

Pinned subsets (IDs in config/matrix.yaml) for reproducibility. Caches to the NAS registry.
"""
from __future__ import annotations


def prepare_ami() -> None:
    raise NotImplementedError("AMI subset fetch + RTTM — MAS-194")


def prepare_librispeech() -> None:
    raise NotImplementedError("LibriSpeech test-clean subset — MAS-195")


def prepare_youtube() -> None:
    raise NotImplementedError("yt-dlp + caption reference — MAS-196")


def main() -> None:
    for fn in (prepare_ami, prepare_librispeech, prepare_youtube):
        try:
            fn()
        except NotImplementedError as e:
            print(f"[todo] {e}")


if __name__ == "__main__":
    main()
