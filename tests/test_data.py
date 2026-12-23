import random

import numpy as np
import pytest
import torch

from dudakoku.data import Batches, collate, cut_words, prepare
from dudakoku.model import IGNORE


def test_batches_cover_everything_once_and_resume():
    frames = np.random.default_rng(0).integers(12, 250, 500)
    batches = Batches(frames, 900)
    batches.set(3)
    keys = list(batches)
    assert sorted(i for b in keys for i, _ in b) == list(range(500))
    assert all(max(frames[i] for i, _ in b) * len(b) <= 900 for b in keys)
    batches.set(3, skip=7)
    assert list(batches) == keys[7:] and len(batches) == len(keys) - 7
    batches.set(4)
    assert list(batches) != keys


def test_cut_words_keeps_text_and_video_together():
    words = [[f"w{i}", i * 0.5 + 0.1, i * 0.5 + 0.4] for i in range(6)]
    rng = random.Random(0)
    for _ in range(200):
        part = cut_words(rng, words, 75)
        if part:
            chosen, a, b = part
            assert 0 <= a < b <= 75 and 2 <= len(chosen) < 6
            assert a / 25 <= chosen[0][1] + 0.04 and b / 25 >= chosen[-1][2]
            others = [w for w in words if w not in chosen]
            assert all(w[2] <= a / 25 + 0.04 or w[1] >= b / 25 - 0.05 for w in others)


@pytest.mark.parametrize("train", [False, True])
def test_prepare(train):
    items = [(torch.randint(0, 256, (n, 96, 96), dtype=torch.uint8), [1, 2], "a") for n in (30, 12)]
    batch = collate(items)
    assert batch["video"].shape == (2, 30, 96, 96) and batch["tokens"].tolist() == [[1, 2]] * 2
    x = prepare(batch["video"], batch["lengths"], train)
    assert x.shape == (2, 30, 88, 88) and torch.isfinite(x).all()
    assert (x[1, 12:] == 0).all() and (x[1, :12] != 0).any()


def test_collate_pads_tokens():
    items = [(torch.zeros(3, 96, 96, dtype=torch.uint8), t, "") for t in ([4], [5, 6, 7])]
    assert collate(items)["tokens"].tolist() == [[4, IGNORE, IGNORE], [5, 6, 7]]
