"""Training data: clips, batches of similar length, and augmentation."""
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .face import INPUT, MEAN, STD
from .model import IGNORE
from .text import normalize_tr

ROOT = Path(__file__).resolve().parents[1]
CLIPS = ROOT / "data/tr-lrs-v3/dataset/tr-lrs-v3"
SPLITS = {"train": 0, "val": 1, "test": 2}

# Video stores brightness as 16..235; the model was trained on 0..255
FULL_RANGE = np.clip((np.arange(256) - 16) * 255 / 219, 0, 255).round().astype(np.uint8)


def read_clip(path):
    """Grey frames [T, 96, 96] of a mouth clip."""
    import av

    with av.open(str(path)) as container:
        frames = []
        for frame in container.decode(video=0):
            plane = frame.planes[0]
            y = np.frombuffer(plane, np.uint8).reshape(-1, plane.line_size)
            frames.append(y[: frame.height, : frame.width])
        return FULL_RANGE[np.stack(frames)]


def cut_words(rng, words, frames, fps=25, least=2):
    """A random run of words and its frame range, or None if the clip is too short.

    The model then also sees sentences that stop in the middle, which is what
    the live mode shows it.
    """
    if len(words) <= least:
        return None
    n = rng.randint(least, len(words) - 1)
    first = rng.choice([0, 0, rng.randint(0, len(words) - n)])  # often from the start
    chosen = words[first : first + n]
    before = words[first - 1][2] if first else 0.0
    after = words[first + n][1] if first + n < len(words) else frames / fps
    # cut in the middle of the gap between words
    a = 0 if first == 0 else int((before + chosen[0][1]) / 2 * fps)
    b = min(frames, math.ceil((chosen[-1][2] + after) / 2 * fps))
    return (chosen, a, b) if b - a >= 10 else None


class Clips(torch.utils.data.Dataset):
    """Items are requested as (index, seed), so an epoch can be repeated exactly."""

    def __init__(self, split, tokenizer, train, max_frames=250, cut=0.3, speed=0.12):
        info = np.load(ROOT / "data/index/tr.npz")
        keep = (info["split"] == SPLITS[split]) & info["usable"] & (info["frames"] <= max_frames)
        keep &= info["frames"] >= 10
        self.rows = np.flatnonzero(keep)
        self.frames = info["frames"][self.rows]
        self.offset = info["offset"]
        self.tokenizer, self.train, self.cut, self.speed = tokenizer, train, cut, speed
        self.blob = None

    def __len__(self):
        return len(self.rows)

    def record(self, i):
        if self.blob is None:  # opened in each worker
            self.blob = np.memmap(ROOT / "data/index/tr.bin", mode="r")
        row = self.rows[i]
        return json.loads(self.blob[self.offset[row] : self.offset[row + 1]].tobytes())

    def __getitem__(self, key):
        i, seed = key if isinstance(key, tuple) else (key, 0)
        record = self.record(i)
        video, text = read_clip(CLIPS / f"{record['id']}.mp4"), record["text"]
        if self.train:
            rng = random.Random(seed)
            if rng.random() < self.cut:
                part = cut_words(rng, record["words"], len(video))
                if part:
                    words, a, b = part
                    new = normalize_tr(" ".join(w[0] for w in words))
                    if new:
                        video, text = video[a:b], new
            # Everyday speech is faster than speeches in parliament
            rate = rng.uniform(1 - self.speed, 1 + self.speed)
            n = max(10, round(len(video) / rate))
            video = video[np.linspace(0, len(video) - 1, n).round().astype(int)]
        tokens = self.tokenizer.encode(text)
        # CTC needs one frame per token, and one more between equal tokens
        need = len(tokens) + sum(a == b for a, b in zip(tokens, tokens[1:]))
        if len(video) < need:
            video = np.repeat(video, math.ceil(need / len(video)), 0)
        return torch.from_numpy(video), tokens, text


class Batches(torch.utils.data.Sampler):
    """Batches of clips of similar length with at most `max_frames` padded frames.

    The order depends only on (seed, epoch); `skip` continues inside an epoch.
    """

    def __init__(self, frames, max_frames, max_clips=48, seed=0, shuffle=True, margin=1.0):
        self.frames, self.max_frames, self.max_clips = np.asarray(frames), max_frames, max_clips
        self.seed, self.shuffle, self.margin = seed, shuffle, margin
        self.epoch = self.skip = 0
        self.batches = self.build(0)

    def build(self, epoch):
        rng = np.random.default_rng((self.seed, epoch))
        noise = rng.uniform(0.95, 1.05, len(self.frames)) if self.shuffle else 1.0
        batches, batch, longest = [], [], 0
        for i in np.argsort(self.frames * noise, kind="stable"):
            length = max(longest, math.ceil(self.frames[i] * self.margin))
            if batch and (length * (len(batch) + 1) > self.max_frames or len(batch) == self.max_clips):
                batches.append(batch)
                batch, length = [], math.ceil(self.frames[i] * self.margin)
            batch.append(int(i))
            longest = length
        batches.append(batch)
        if self.shuffle:
            rng.shuffle(batches)
        return batches

    def set(self, epoch, skip=0):
        self.epoch, self.skip = epoch, skip
        if self.shuffle:
            self.batches = self.build(epoch)

    def __len__(self):
        return len(self.batches) - self.skip

    def __iter__(self):
        for n in range(self.skip, len(self.batches)):
            yield [(i, hash((self.seed, self.epoch, i))) for i in self.batches[n]]


def collate(items):
    lengths = torch.tensor([len(v) for v, _, _ in items])
    video = torch.zeros(len(items), int(lengths.max()), *items[0][0].shape[1:], dtype=torch.uint8)
    tokens = torch.full((len(items), max(len(t) for _, t, _ in items)), IGNORE)
    for n, (v, t, _) in enumerate(items):
        video[n, : len(v)] = v
        tokens[n, : len(t)] = torch.tensor(t)
    return {"video": video, "lengths": lengths, "tokens": tokens, "texts": [t for _, _, t in items]}


def prepare(video, lengths, train, dtype=torch.float32):
    """uint8 [B, T, 96, 96] on any device -> normalised [B, T, 88, 88], padding = 0.

    In training every clip gets its own shift, rotation, scale, mirror image,
    light, blur and noise, and short gaps in time. The training videos are TV
    pictures; this is what prepares the model for webcams.
    """
    b, t, h, w = video.shape
    device = video.device
    x = video.to(dtype) / 255
    if train:
        def rand(low, high):
            return torch.empty(b, device=device, dtype=dtype).uniform_(low, high)

        angle, scale = rand(-0.14, 0.14), rand(0.88, 1.12) * INPUT / w
        flip = torch.where(rand(0, 1) < 0.5, -1.0, 1.0).to(dtype)
        cos, sin = torch.cos(angle) * scale, torch.sin(angle) * scale
        theta = torch.stack([
            torch.stack([cos * flip, -sin, rand(-0.1, 0.1)], 1),
            torch.stack([sin * flip, cos, rand(-0.1, 0.1)], 1)], 1)
        grid = F.affine_grid(theta.float(), (b, 1, INPUT, INPUT), align_corners=False).to(dtype)
        x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)  # frames as channels

        one = (b, 1, 1, 1)
        x = x.clamp_min(1e-4) ** torch.exp(rand(-0.4, 0.4)).view(one)
        x = (x - 0.5) * rand(0.7, 1.3).view(one) + 0.5 + rand(-0.15, 0.15).view(one)
        # a light from one side
        ramp = torch.linspace(-1, 1, INPUT, device=device, dtype=dtype)
        x = x + rand(-0.15, 0.15).view(one) * ramp + rand(-0.1, 0.1).view(one) * ramp[:, None]
        blurred = F.avg_pool2d(x, 3, 1, 1)
        x = torch.lerp(x, blurred, (rand(-1, 1).clamp_min(0)).view(one))
        x = x + torch.randn_like(x) * (rand(-0.04, 0.04).clamp_min(0)).view(one)
        x = x.clamp(0, 1)
    else:
        m = (h - INPUT) // 2
        x = x[..., m : m + INPUT, m : m + INPUT]
    x = (x - MEAN) / STD
    frame = torch.arange(t, device=device)[None]
    hide = frame >= lengths[:, None]
    if train:
        # one gap of up to 0.4 s per second of video, as in Auto-AVSR
        for _ in range(math.ceil(t / 25)):
            active = torch.rand(b, device=device) < (lengths / t)
            size = torch.randint(0, 10, (b,), device=device) * active
            start = (torch.rand(b, device=device) * (lengths - size).clamp_min(1)).long()
            hide = hide | ((frame >= start[:, None]) & (frame < (start + size)[:, None]))
    return x.masked_fill(hide[..., None, None], 0.0)
