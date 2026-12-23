"""Model and decoding checks.

Two tests compare with the original Auto-AVSR code and weights. They run when
AUTO_AVSR points to a clone of github.com/mpc001/auto_avsr and the public
checkpoint is in pretrained/; otherwise they are skipped.
"""
import itertools
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from dudakoku.decode import NEG, CTCPrefixScorer, beam, collapse
from dudakoku.model import IGNORE, LipReader, load_pretrained

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "pretrained" / "vsr_trlrs2lrs3vox2avsp_base.pth"
REFERENCE = os.environ.get("AUTO_AVSR")


def small(vocab=12):
    torch.manual_seed(0)
    return LipReader(vocab, dim=32, heads=4, hidden=64, encoder_layers=2, decoder_layers=2, kernel=7)


def test_ctc_prefix_score_matches_enumeration():
    """Compare with the sum over every possible path of a tiny problem."""
    rng = np.random.default_rng(0)
    time, vocab, eos = 5, 4, 3
    logits = rng.normal(size=(time, vocab))
    log_probs = logits - np.log(np.exp(logits).sum(1, keepdims=True))
    paths = {}
    for path in itertools.product(range(vocab), repeat=time):
        out = tuple(collapse(path))
        paths[out] = paths.get(out, 0) + np.exp(sum(log_probs[t, s] for t, s in enumerate(path)))

    scorer = CTCPrefixScorer(log_probs, eos)
    state, last, prefix = scorer.start(), np.array([-1]), ()
    for token in (1, 1, 2):
        scores, (n, b) = scorer.extend(state, last, np.array([[1, 2, eos]]))
        for k, c in enumerate((1, 2)):
            want = sum(p for out, p in paths.items() if out[: len(prefix) + 1] == prefix + (c,))
            assert np.exp(scores[0, k]) == pytest.approx(want, rel=1e-9)
        assert np.exp(scores[0, 2]) == pytest.approx(paths.get(prefix, 0), rel=1e-9)
        k = (1, 2).index(token)
        state, last, prefix = (n[:, k], b[:, k]), np.array([token]), prefix + (token,)


def test_padding_does_not_change_a_clip():
    model = small().eval()
    a, b = torch.randn(1, 9, 88, 88), torch.randn(1, 14, 88, 88)
    batch = torch.zeros(2, 14, 88, 88)
    batch[0, :9], batch[1] = a[0], b[0]
    pad = torch.arange(14)[None] >= torch.tensor([9, 14])[:, None]
    with torch.no_grad():
        together, alone = model.encode(batch, pad), model.encode(a)
    assert torch.allclose(together[0, :9], alone[0], atol=1e-5)


def test_decoding_with_cache_equals_full_pass():
    model = small().eval()
    encoded, tokens = torch.randn(1, 10, 32), torch.tensor([[11, 3, 5, 5, 2]])
    with torch.no_grad():
        memory = model.decoder.memory(encoded)
        full, _ = model.decoder(tokens, memory)
        past, steps = None, []
        for i in range(tokens.shape[1]):
            out, past = model.decoder(tokens[:, i : i + 1], memory, None, past)
            steps.append(out)
    assert torch.allclose(torch.cat(steps, 1), full, atol=1e-5)


def test_model_can_learn_and_beam_reads_it_back():
    model = small()
    video = torch.randn(2, 20, 24, 24)  # small frames: the front-end accepts any size
    lengths = torch.tensor([20, 16])
    targets = torch.tensor([[3, 7, 7, 2], [5, 1, IGNORE, IGNORE]])
    video[1, 16:] = 0
    optimizer = torch.optim.AdamW(model.parameters(), 3e-3)
    model.train()
    first = None
    for _ in range(120):
        out = model(video, lengths, targets)
        first = first or out["loss"].item()
        optimizer.zero_grad()
        out["loss"].backward()
        optimizer.step()
    assert out["loss"].item() < first / 3
    model.eval()
    with torch.no_grad():
        assert beam(model, model.encode(video[:1]), 4)[0].tokens == [3, 7, 7, 2]
        assert beam(model, model.encode(video[1:, :16]), 4)[0].tokens == [5, 1]


def test_beam_ends_on_silence_and_limits():
    model = small().eval()
    with torch.no_grad():
        best = beam(model, model.encode(torch.zeros(1, 3, 88, 88)), 3, max_tokens=2)[0]
    assert len(best.tokens) <= 2 and best.score > NEG


needs_reference = pytest.mark.skipif(
    not (REFERENCE and WEIGHTS.exists()), reason="needs AUTO_AVSR and pretrained weights")


@pytest.fixture(scope="module")
def both():
    sys.path.insert(0, REFERENCE)
    from espnet.nets.pytorch_backend.e2e_asr_conformer import E2E

    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True, mmap=True)
    reference = E2E(5049, "video").eval()
    reference.load_state_dict(state)
    ours = LipReader(5049, ctc_weight=0.1).eval()
    load_pretrained(ours, WEIGHTS, same_vocab=True)
    return ours, reference


@needs_reference
def test_same_numbers_as_auto_avsr(both):
    ours, reference = both
    video = torch.randn(1, 30, 88, 88, generator=torch.Generator().manual_seed(1))
    tokens = torch.tensor([[5048, 12, 700, 33]])
    with torch.no_grad():
        want = reference.encoder(reference.proj_encoder(reference.frontend(video.unsqueeze(2))), None)[0]
        got = ours.encode(video)
        assert torch.allclose(got, want, atol=2e-4), (got - want).abs().max()
        mask = torch.ones(4, 4, dtype=torch.bool).tril()[None]
        want = reference.decoder(tokens, mask, want, None)[0]
        got = ours.decoder(tokens, ours.decoder.memory(got))[0]
        assert torch.allclose(got, want, atol=2e-3), (got - want).abs().max()


@needs_reference
def test_same_loss_as_auto_avsr(both):
    ours, reference = both
    video = torch.randn(1, 30, 88, 88, generator=torch.Generator().manual_seed(2))
    lengths, targets = torch.tensor([30]), torch.tensor([[12, 700, 33]])
    with torch.no_grad():
        want = reference(video.unsqueeze(2), lengths, targets)
        got = ours(video, lengths, targets)
    assert got["ctc"].item() == pytest.approx(float(want[1]), rel=1e-3)
    # Auto-AVSR minimises a KL divergence and this code a cross-entropy; they
    # differ by the constant entropy of the smoothed target.
    n, v, e = 4, 5049, 0.1
    low = e / (v - 1)
    entropy = -n * ((1 - e) * np.log(1 - e) + (v - 1) * low * np.log(low))
    assert got["attention"].item() - entropy == pytest.approx(float(want[2]), rel=2e-3)
