"""Fine-tune the lip-reading model. Made to run a few hours a day.

    python scripts/train.py --run tr --hours 5      # start, or continue where it stopped

Stop it at any time with scripts/switch.py, Ctrl+C or by creating
runs/<run>/STOP: the state is saved and nothing is lost. A checkpoint is also
written every 20 minutes.
"""
import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dudakoku.control import Lock  # noqa: E402
from dudakoku.data import Batches, Clips, collate, prepare  # noqa: E402
from dudakoku.decode import greedy  # noqa: E402
from dudakoku.model import VOCAB_LAYERS, LipReader, load_pretrained  # noqa: E402
from dudakoku.text import Tokenizer, error_rates  # noqa: E402


def options():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--run", default="tr")
    p.add_argument("--hours", type=float, default=5, help="stop after this long")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--frames", type=int, default=900, help="video frames per batch")
    p.add_argument("--accumulate", type=int, default=2, help="batches per update")
    p.add_argument("--lr", type=float, default=1e-3, help="new (vocabulary) layers")
    p.add_argument("--pretrained-lr", type=float, default=5e-5, help="everything else")
    p.add_argument("--hold", type=int, default=1500, help="updates before the pretrained part moves")
    p.add_argument("--warmup", type=int, default=1500)
    p.add_argument("--weight-decay", type=float, default=0.03)
    p.add_argument("--ctc-weight", type=float, default=0.3)
    p.add_argument("--workers", type=int, default=1, help="each prepares about 6000 frames/s and takes 0.6 GB of RAM")
    p.add_argument("--validate-every", type=int, default=2500, help="updates")
    p.add_argument("--save-minutes", type=float, default=20)
    p.add_argument("--max-updates", type=int, default=0, help="stop early (short trials)")
    p.add_argument("--reserve-gb", type=float, default=0.8, help="VRAM left for other programs")
    p.add_argument("--init", default="pretrained/vsr_trlrs2lrs3vox2avsp_base.pth")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def claim_gpu(reserve_gb, need_gb=8.0):
    """Refuse to start on a busy card, and never spill into system memory."""
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free,memory.total",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
    free, total = (int(v) / 1024 for v in out.stdout.splitlines()[0].split(","))
    limit = free - reserve_gb
    if limit < need_gb:
        sys.exit(f"Only {free:.1f} GB of GPU memory is free; close games, renders or other models first.")
    torch.cuda.set_per_process_memory_fraction(limit / total)


def stay_awake():
    """Keep Windows from going to sleep while this process runs. The screen may turn off."""
    if os.name == "nt":
        import ctypes
        continuous, system_required = 0x80000000, 0x00000001
        if not ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(continuous | system_required)):
            print("warning: could not prevent sleep", flush=True)


def trim_memory(*_):
    """Give RAM that was only needed to start (library code, the loaded state) back to Windows.

    Pages that are still in use come back by themselves, so call this rarely.
    """
    if os.name == "nt":
        import ctypes
        everything = ctypes.c_size_t(-1)
        ctypes.windll.kernel32.SetProcessWorkingSetSize(ctypes.c_void_p(-1), everything, everything)


class Average:
    """Slow-moving average of the weights, kept in system memory."""

    def __init__(self, model, decay=0.9998, every=50):
        self.keep, self.every = decay ** every, every
        self.state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model, step):
        if step % self.every:
            return
        keep = min(self.keep, step / (step + 10 * self.every))  # follow quickly at the start
        for k, v in model.state_dict().items():
            v = v.detach().cpu()
            if v.is_floating_point():
                self.state[k].lerp_(v, 1 - keep)
            else:
                self.state[k].copy_(v)

    @torch.no_grad()
    def swap(self, model):
        """Exchange the model's weights and the average. Needs no memory for a second copy."""
        for k, v in model.state_dict().items():
            current = v.detach().cpu().clone()
            v.copy_(self.state[k])
            self.state[k] = current


def save(path, data):
    temporary = path.with_suffix(".tmp")
    torch.save(data, temporary)
    os.replace(temporary, path)  # an interrupted write never damages the old file


@torch.no_grad()
def validate(model, average, loader, device, dtype, tokenizer):
    """Loss and greedy CTC error rates of the averaged weights."""
    average.swap(model)
    model.eval()
    sums, refs, hyps, n = {}, [], [], 0
    for batch in loader:
        lengths, tokens = batch["lengths"].to(device), batch["tokens"].to(device)
        video = prepare(batch["video"].to(device), lengths, train=False)
        with torch.autocast(device, dtype=dtype):
            out = model(video, lengths, tokens)
            pad = torch.arange(video.shape[1], device=device)[None] >= lengths[:, None]
            log_probs = model.ctc(model.encode(video, pad))
        for i, text in enumerate(batch["texts"]):
            refs.append(text)
            hyps.append(tokenizer.decode(greedy(log_probs[i, : lengths[i]])))
        for k, v in out.items():
            sums[k] = sums.get(k, 0) + v.item() * len(refs[n:])
        n = len(refs)
    average.swap(model)
    model.train()
    examples = [{"ref": refs[i], "hyp": hyps[i]} for i in range(0, n, max(1, n // 6))][:6]
    return {**{k: v / n for k, v in sums.items()}, **error_rates(refs, hyps)}, examples


def main():
    args = options()
    run = ROOT / "runs" / args.run
    run.mkdir(parents=True, exist_ok=True)
    last, stop_file = run / "last.pt", run / "STOP"
    lock = Lock(run)
    if not lock.acquire(wait=3):
        sys.exit(f"The run '{args.run}' is already training.")
    stop_file.unlink(missing_ok=True)
    device, dtype = args.device, torch.bfloat16
    stay_awake()
    if device == "cuda":
        claim_gpu(args.reserve_gb)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True

    def log(kind, **values):
        values = {k: round(v, 5) if isinstance(v, float) else v for k, v in values.items()}
        line = json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "kind": kind, **values}, ensure_ascii=False)
        with open(run / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(line + "\n")
        print(line, flush=True)

    tokenizer = Tokenizer(ROOT / "assets/tr/tokenizer.model", ROOT / "assets/tr/units.txt")
    train, val = Clips("train", tokenizer, True), Clips("val", tokenizer, False)
    val.rows, val.frames = val.rows[::14], val.frames[::14]  # about 800 clips from every recording
    # clips may be slowed down by up to 12 %, so leave room for it
    batches = Batches(train.frames, args.frames, margin=1 / (1 - train.speed))

    def loader(dataset, sampler, workers):
        return torch.utils.data.DataLoader(dataset, batch_sampler=sampler, num_workers=workers,
                                           collate_fn=collate, pin_memory=device == "cuda",
                                           prefetch_factor=6 if workers else None,
                                           worker_init_fn=trim_memory)

    val_loader = loader(val, Batches(val.frames, args.frames, shuffle=False), 0)

    model = LipReader(len(tokenizer), ctc_weight=args.ctc_weight)
    load_pretrained(model, ROOT / args.init, same_vocab=False)
    model.to(device).train()
    new = [p for n, p in model.named_parameters() if n.startswith(VOCAB_LAYERS)]
    old = [p for n, p in model.named_parameters() if not n.startswith(VOCAB_LAYERS)]
    optimizer = torch.optim.AdamW([{"params": new, "peak": args.lr}, {"params": old, "peak": args.pretrained_lr}],
                                  lr=0.0, betas=(0.9, 0.98), weight_decay=args.weight_decay,
                                  fused=device == "cuda")
    average = Average(model)
    updates_per_epoch = len(batches) // args.accumulate
    total = args.epochs * updates_per_epoch
    step = epoch = position = 0
    best = float("inf")
    if last.exists():
        # On the GPU everything is copied out, so the 4 GB file can be read in place instead of
        # into RAM. On the CPU the optimizer keeps the loaded tensors, and Windows does not
        # replace a file that is still open.
        state = torch.load(last, map_location="cpu", weights_only=True, mmap=device == "cuda")
        for key in ("epochs", "frames", "accumulate"):
            if state["args"][key] != vars(args)[key]:
                sys.exit(f"--{key} was {state['args'][key]} when this run started; keep it, or use a new --run name.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        for k, v in state["average"].items():
            average.state[k].copy_(v)
        step, epoch, position, best = state["step"], state["epoch"], state["position"], state["best"]
        del state
        trim_memory()
    log("start", step=step, epoch=epoch, total_updates=total, updates_per_epoch=updates_per_epoch,
        clips=len(train), args=vars(args))

    def set_rates():
        def shape(s, begin):
            if s < begin:
                return 0.0
            rise = min(1.0, (s - begin + 1) / args.warmup)
            return rise * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))

        new_group, old_group = optimizer.param_groups
        new_group["lr"] = args.lr * shape(step, 0)
        old_group["lr"] = args.pretrained_lr * shape(step, args.hold)
        moving = step >= args.hold
        if old[0].requires_grad != moving:
            for p in old:
                p.requires_grad_(moving)

    def checkpoint():
        save(last, {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "average": average.state,
                    "step": step, "epoch": epoch, "position": position, "best": best, "args": vars(args)})

    stop = {"now": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(now=True))
    began = saved = window = time.time()
    seen, sums, count, skipped = 0, {}, 0, 0
    settled = step + 30  # by then the GPU libraries are loaded
    while step < total and not stop["now"]:
        batches.set(epoch, position)
        pending = 0
        for batch in loader(train, batches, args.workers):
            if pending == 0:
                set_rates()
            lengths, tokens = batch["lengths"].to(device), batch["tokens"].to(device)
            video = prepare(batch["video"].to(device, non_blocking=True), lengths, train=True)
            with torch.autocast(device, dtype=dtype):
                out = model(video, lengths, tokens)
            (out["loss"] / args.accumulate).backward()
            position, pending = position + 1, pending + 1
            seen, count = seen + int(batch["lengths"].sum()), count + 1
            for k, v in out.items():
                sums[k] = sums.get(k, 0) + v.detach()
            if pending < args.accumulate:
                continue
            pending = 0
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            if torch.isfinite(norm):
                optimizer.step()
            else:
                skipped += 1
            optimizer.zero_grad(set_to_none=True)
            step += 1
            average.update(model, step)
            if step == settled:
                trim_memory()

            if step % 100 == 0:
                now = time.time()
                log("train", step=step, epoch=round(step / updates_per_epoch, 3),
                    **{k: (v / count).item() for k, v in sums.items()}, grad=norm.item(), skipped=skipped,
                    lr=optimizer.param_groups[1]["lr"], frames_per_sec=round(seen / (now - window)),
                    hours_left=(total - step) * (now - window) / 100 / 3600)
                seen, sums, count, window = 0, {}, 0, now
            if step % args.validate_every == 0:
                values, examples = validate(model, average, val_loader, device, dtype, tokenizer)
                log("validation", step=step, epoch=round(step / updates_per_epoch, 3), **values)
                for example in examples:
                    log("example", **example)
                if values["wer"] < best:
                    best = values["wer"]
                    save(run / "best.pt", {k: v.half() if v.is_floating_point() else v
                                                              for k, v in average.state.items()})
                trim_memory()
                window = time.time()
            if time.time() - saved > args.save_minutes * 60:
                checkpoint()
                saved = window = time.time()
            stop["now"] |= (stop_file.exists() or time.time() - began > args.hours * 3600
                            or (args.max_updates and step >= args.max_updates))
            if stop["now"] or step >= total:
                break
        else:
            optimizer.zero_grad(set_to_none=True)
            epoch, position = epoch + 1, 0
    checkpoint()
    log("stop", step=step, epoch=round(step / updates_per_epoch, 3), hours=(time.time() - began) / 3600)
    stop_file.unlink(missing_ok=True)
    lock.release()


if __name__ == "__main__":
    main()
