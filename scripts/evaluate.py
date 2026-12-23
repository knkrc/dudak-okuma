"""Accuracy of the Turkish model on clips it has never seen, in both modes.

    python scripts/evaluate.py --weights runs/tr/best.pt --clips 500

The reference texts were written by a speech recogniser (Whisper), so these
are differences from that recogniser, not from what was really said.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dudakoku.data import CLIPS, Clips, read_clip  # noqa: E402
from dudakoku.reader import Reader  # noqa: E402
from dudakoku.text import edit_distance, error_rates  # noqa: E402


def interval(refs, hyps, rounds=1000):
    """95 % range of the word error rate, by drawing the clips again."""
    errors = np.array([edit_distance(r.split(), h.split()) for r, h in zip(refs, hyps)])
    words = np.array([len(r.split()) for r in refs])
    pick = np.random.default_rng(0).integers(0, len(refs), (rounds, len(refs)))
    return np.percentile(errors[pick].sum(1) / words[pick].sum(1), [2.5, 97.5])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="models/tr/model.pth")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--clips", type=int, default=500)
    parser.add_argument("--beam", type=int, default=10)
    parser.add_argument("--device")
    args = parser.parse_args()
    reader = Reader("tr", args.device, ROOT / args.weights)
    data = Clips(args.split, reader.tokenizer, train=False)
    chosen = np.random.default_rng(0).permutation(len(data))[: args.clips]
    refs, drafts, finals, start = [], [], [], time.time()
    for i in chosen:
        record = data.record(i)
        result = reader.read(read_clip(CLIPS / f"{record['id']}.mp4"), args.beam)
        refs.append(record["text"])
        drafts.append(result["draft"])
        finals.append(result["final"])
    for ref, draft, final in list(zip(refs, drafts, finals))[:8]:
        print(f"\nsaid : {ref}\nlive : {draft}\nfinal: {final}")
    print(f"\n{args.split}: {len(refs)} clips, {reader.device}, {time.time() - start:.0f} s")
    for name, hyps in (("live", drafts), ("sentence end", finals)):
        r, (low, high) = error_rates(refs, hyps), interval(refs, hyps)
        print(f"{name:>13}: WER {r['wer']:.1%} (95 % range {low:.1%} to {high:.1%})  CER {r['cer']:.1%}")


if __name__ == "__main__":
    main()
