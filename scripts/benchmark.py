"""How long the model takes on this computer, for sentences of 2 to 10 seconds.

    python scripts/benchmark.py            # fastest device
    python scripts/benchmark.py --device cpu
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dudakoku.live import MIN_NEW  # noqa: E402
from dudakoku.reader import LiveSentence, Reader, available_languages  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device")
    parser.add_argument("--language", default=available_languages()[0])
    parser.add_argument("--beam", type=int, default=10)
    args = parser.parse_args()
    reader = Reader(args.language, args.device)
    rng = np.random.default_rng(0)
    reader.read(rng.integers(0, 255, (50, 96, 96), np.uint8), 2)
    print(f"device: {reader.device}\nsentence   live update   end of sentence")
    for seconds in (2, 5, 10):
        crops = rng.integers(0, 255, (seconds * 25, 96, 96), np.uint8)
        live, updates = LiveSentence(reader), []
        live.add(crops[: -5 * MIN_NEW])
        reader.draft(live.encode())
        for i in range(5):
            stop = len(crops) - (4 - i) * MIN_NEW
            start = time.perf_counter()
            live.add(crops[stop - MIN_NEW: stop])
            reader.draft(live.encode())
            updates.append(time.perf_counter() - start)
        # Random pictures give no real sentence, so read as many tokens as speech would have
        start = time.perf_counter()
        from dudakoku import decode
        encoded = reader.encode(reader.features(crops))
        decode.beam(reader.model, encoded, args.beam, reader.ctc_weight, max_tokens=seconds * 4)
        final = time.perf_counter() - start
        print(f"{seconds:>5} s {statistics.median(updates) * 1000:>10.0f} ms {final * 1000:>14.0f} ms")


if __name__ == "__main__":
    main()
