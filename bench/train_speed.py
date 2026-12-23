"""Measure real training speed of the Auto-AVSR base lip-reading model.

Uses the original model code with random mouth crops, so no dataset is needed.
Clip lengths vary from step to step, as in real training. Data loading is NOT
included: the result is the upper bound set by the GPU.

    python bench/train_speed.py --reference <path to a clone of mpc001/auto_avsr>

Every setting runs for a fixed time (--seconds), so the script always ends.
"""
import argparse
import json
import random
import subprocess
import sys
import time

import torch

# TR-LRS v3 training split: 207.8 h at 25 fps
EPOCH_FRAMES = int(207.8 * 3600 * 25)
VOCAB = 1000 + 2  # sentencepiece units + blank + sos/eos
CROP = 88


def free_vram_gb():
    """Free VRAM as the driver sees it. torch.cuda.mem_get_info() ignores other
    programs on Windows and reports too much."""
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True).stdout
    free, total = (int(v) / 1024 for v in out.splitlines()[0].split(","))
    return free, total


def make_batch(rng, max_frames, device):
    # Median about 3 s, 0.5 to 10 s, like the dataset
    clip = int(min(250, max(13, rng.lognormvariate(4.3, 0.55))))
    clips = min(64, max(1, max_frames // clip))
    lengths = torch.tensor([clip] + [rng.randint(int(clip * 0.9), clip) for _ in range(clips - 1)])
    x = torch.randn(clips, clip, 1, CROP, CROP, device=device)
    y = torch.randint(1, VOCAB - 1, (clips, max(2, clip // 25 * 4)), device=device)
    return x, lengths.to(device), y, int(lengths.sum())


def run(model, optimizer, max_frames, dtype, device, warmup, seconds):
    rng = random.Random(0)
    torch.cuda.reset_peak_memory_stats()
    marks = []  # (time, frames so far)
    frames = steps = 0
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    while True:
        x, lengths, y, n = make_batch(rng, max_frames, device)
        with torch.autocast("cuda", dtype=dtype):
            loss = model(x, lengths, y)[0]
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        steps += 1
        if steps == warmup:
            marks.append((time.perf_counter(), 0))
        elif steps > warmup:
            frames += n
            marks.append((time.perf_counter(), frames))
            if marks[-1][0] - marks[0][0] >= seconds:
                break
    middle = marks[len(marks) // 2]

    def rate(a, b):
        return (b[1] - a[1]) / (b[0] - a[0])

    fps = rate(marks[0], marks[-1])
    return {
        "max_frames": max_frames,
        "dtype": str(dtype).replace("torch.", ""),
        "steps": steps - warmup,
        "frames_per_sec": round(fps),
        "first_half": round(rate(marks[0], middle)),
        "second_half": round(rate(middle, marks[-1])),
        "hours_per_epoch": round(EPOCH_FRAMES / fps / 3600, 2),
        "peak_gb": round(torch.cuda.max_memory_reserved() / 1024**3, 2),
        "loss_finite": bool(torch.isfinite(loss)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True)
    parser.add_argument("--frames", type=int, nargs="+", default=[600, 900])
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--seconds", type=float, default=20)
    parser.add_argument("--reserve-gb", type=float, default=0.8,
                        help="VRAM left for the CUDA context and other programs")
    args = parser.parse_args()

    sys.path.insert(0, args.reference)
    from espnet.nets.pytorch_backend.e2e_asr_conformer import E2E

    # Windows silently spills into system RAM when VRAM runs out, which looks
    # like a very slow GPU. Set a limit so that it fails with out-of-memory.
    free, total = free_vram_gb()
    limit = free - args.reserve_gb
    torch.cuda.set_per_process_memory_fraction(limit / total)
    print(f"{torch.cuda.get_device_name()} | free {free:.1f} of {total:.1f} GB | limit {limit:.1f} GB", flush=True)

    model = E2E(VOCAB, "video").to("cuda").train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, betas=(0.9, 0.98), weight_decay=0.03)
    print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M | torch {torch.__version__}", flush=True)

    for max_frames in args.frames:
        try:
            result = run(model, optimizer, max_frames, getattr(torch, args.dtype), "cuda", args.warmup, args.seconds)
        except torch.OutOfMemoryError:
            result = {"max_frames": max_frames, "error": "out of memory"}
            optimizer.zero_grad(set_to_none=True)
        print(json.dumps(result), flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
