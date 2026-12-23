"""Read the lips in a video file and compare with its subtitles.

    python scripts/evaluate_video.py talk.mp4 --srt talk.srt --language en
"""
import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dudakoku.face import FPS, FaceTracker, crops_from_video  # noqa: E402
from dudakoku.reader import Reader  # noqa: E402
from dudakoku.text import NORMALIZE, error_rates  # noqa: E402


def read_srt(path):
    stamp = r"(\d+):(\d+):(\d+)[,.](\d+)"
    for block in re.split(r"\n\s*\n", Path(path).read_text(encoding="utf-8-sig").strip()):
        m = re.search(stamp + r"\s*-->\s*" + stamp, block)
        if m:
            v = [int(x) for x in m.groups()]
            start, end = (v[i] * 3600 + v[i + 1] * 60 + v[i + 2] + v[i + 3] / 1000 for i in (0, 4))
            yield start, end, " ".join(block[m.end():].split())


def join(captions, seconds):
    """Merge captions up to a length, ending at a full stop where possible."""
    out = []
    for start, end, text in captions:
        if out and end - out[-1][0] <= seconds and not re.search(r"[.!?]\W*$", out[-1][2]):
            out[-1] = (out[-1][0], end, out[-1][2] + " " + text)
        else:
            out.append((start, end, text))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("--srt", required=True)
    parser.add_argument("--language", default="en")
    parser.add_argument("--device")
    parser.add_argument("--beam", type=int, default=10)
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--end", type=float, default=float("inf"))
    parser.add_argument("--max-seconds", type=float, default=10)
    args = parser.parse_args()

    cache = Path(args.video).with_suffix(f".{args.start:g}-{args.end:g}.npz")
    if cache.exists():
        data = np.load(cache)
        crops, found = data["crops"], float(data["found"])
    else:
        t = time.perf_counter()
        crops, found = crops_from_video(args.video, FaceTracker(ROOT / "models/face_landmarker.task"),
                                        args.start, args.end)
        np.savez_compressed(cache, crops=crops, found=found)
        print(f"mouth crops: {len(crops) / FPS:.0f} s of video in {time.perf_counter() - t:.0f} s")
    print(f"face found in {found:.0%} of frames")

    reader, normalize = Reader(args.language, args.device), NORMALIZE[args.language]
    refs, drafts, finals, spent, length = [], [], [], 0, 0
    for start, end, text in join(read_srt(args.srt), args.max_seconds):
        a, b = int((start - args.start) * FPS), int((end - args.start) * FPS)
        if a < 0 or b > len(crops) or b - a < 10:
            continue
        result = reader.read(crops[a:b], args.beam)
        refs.append(normalize(text)), drafts.append(result["draft"]), finals.append(result["final"])
        spent, length = spent + result["seconds"], length + (b - a) / FPS
        print(f"\n[{start:.1f}-{end:.1f}] {refs[-1]}\n   draft: {drafts[-1]}\n   final: {finals[-1]}", flush=True)
    for name, hyp in (("draft", drafts), ("final", finals)):
        r = error_rates(refs, hyp)
        print(f"\n{name}: WER {r['wer']:.1%}  CER {r['cer']:.1%}  ({r['words']} words)", end="")
    print(f"\n{reader.device}, {torch.get_num_threads()} threads: {spent / max(length, 1e-9):.2f} s per second of video")


if __name__ == "__main__":
    main()
