"""Turning encoder output into tokens.

greedy()  - best CTC path. One pass, for the text shown while speaking.
beam()    - joint CTC + attention beam search, for the final text of a sentence.
"""
from dataclasses import dataclass, field

import numpy as np
import torch

from .model import BLANK

NEG = -1e30


def collapse(ids):
    """CTC rule: merge repeats, then drop blanks."""
    out, last = [], None
    for i in ids:
        if i != last and i != BLANK:
            out.append(int(i))
        last = i
    return out


def greedy(log_probs):
    """log_probs [T, V] -> token ids."""
    return collapse(log_probs.argmax(-1).tolist())


class CTCPrefixScorer:
    """Probability that the CTC output starts with a given prefix.

    The usual recursion over time is written with cumulative log-sums, so a
    step costs a few array operations instead of a Python loop over frames.
    """

    def __init__(self, log_probs, eos):
        self.p = np.asarray(log_probs, dtype=np.float64)  # [T, V]
        self.eos = eos
        self.cum = np.cumsum(self.p, axis=0)
        self.cum_blank = self.cum[:, BLANK]

    def start(self):
        """State of the empty prefix: log-prob of ending in (non-blank, blank) at each t."""
        time = len(self.p)
        return np.full((1, time), NEG), self.cum_blank[None].copy()

    def extend(self, state, last, candidates):
        """Score every candidate token for every prefix.

        state: (r_n, r_b), each [B, T]; last [B] last token (-1 if none);
        candidates [B, K]. Returns scores [B, K] and the new state [B, K, T].
        """
        r_n, r_b = state
        total = np.logaddexp(r_n, r_b)
        repeat = candidates == last[:, None]
        # log-prob that the prefix is complete before frame t; a repeated token
        # needs a blank in between
        phi = np.where(repeat[..., None], r_b[:, None], total[:, None])
        begin = np.where(last < 0, 0.0, NEG)[:, None, None]
        phi = np.concatenate([np.broadcast_to(begin, phi.shape[:2] + (1,)), phi[..., :-1]], -1)

        p = np.moveaxis(self.p[:, candidates], 0, -1)      # [B, K, T]
        s = np.moveaxis(self.cum[:, candidates], 0, -1)
        # r_n(t) = logadd(r_n(t-1), phi(t)) + p(t)
        new_n = np.logaddexp.accumulate(phi - (s - p), axis=-1) + s
        # r_b(t) = logadd(r_b(t-1), r_n(t-1)) + blank(t)
        before = np.concatenate([np.full(new_n.shape[:2] + (1,), NEG), new_n[..., :-1]], -1)
        blank_before = self.cum_blank - self.p[:, BLANK]
        new_b = np.logaddexp.accumulate(before - blank_before, axis=-1) + self.cum_blank
        scores = np.logaddexp.reduce(phi + p, axis=-1)

        is_eos = candidates == self.eos
        if is_eos.any():  # ending here: the whole output equals the prefix
            scores = np.where(is_eos, total[:, -1:], scores)
        return scores, (np.maximum(new_n, NEG), np.maximum(new_b, NEG))


@dataclass(order=True)
class Hypothesis:
    score: float
    tokens: list = field(compare=False)


@torch.inference_mode()
def beam(model, encoded, beam_size=10, ctc_weight=0.3, length_bonus=0.0, max_tokens=None):
    """encoded [1, T, D] -> hypotheses, best first."""
    device, eos = encoded.device, model.eos
    log_probs = model.ctc(encoded)[0].cpu().numpy()
    time = len(log_probs)
    max_tokens = max_tokens or time
    ctc = CTCPrefixScorer(log_probs, eos)
    memory = model.decoder.memory(encoded)
    candidates_per_beam = min(model.vocab - 1, int(beam_size * 1.5) + 1)

    prefixes, last = [[]], np.array([-1])
    attention_score, ctc_state = np.zeros(1), ctc.start()
    past, tokens = None, torch.full((1, 1), eos, device=device)
    finished = []

    for step in range(max_tokens + 1):
        n = len(prefixes)
        expanded = [(k.expand(n, -1, -1, -1), v.expand(n, -1, -1, -1)) for k, v in memory]
        logits, past = model.decoder(tokens, expanded, None, past)
        step_scores = logits[:, -1].float().log_softmax(-1)
        step_scores[:, BLANK] = NEG
        top = step_scores.topk(candidates_per_beam, dim=-1)
        candidates, attention = top.indices.cpu().numpy(), top.values.cpu().double().numpy()
        # always give the end of the sentence a chance
        missing = ~(candidates == eos).any(1)
        if missing.any():
            candidates[missing, -1] = eos
            attention[missing, -1] = step_scores[:, eos].cpu().double().numpy()[missing]
        if step == max_tokens:
            attention = np.where(candidates == eos, attention, NEG)

        ctc_scores, (new_n, new_b) = ctc.extend(ctc_state, last, candidates)
        attention = attention_score[:, None] + attention
        joint = ((1 - ctc_weight) * attention + ctc_weight * ctc_scores
                 + length_bonus * (step + 1))

        order = np.argsort(-joint, axis=None)[:beam_size]
        rows, cols = np.unravel_index(order, joint.shape)
        alive = []
        for r, c in zip(rows, cols):
            if joint[r, c] <= NEG / 2:
                continue
            if candidates[r, c] == eos:
                finished.append(Hypothesis(float(joint[r, c]), prefixes[r]))
            else:
                alive.append((r, c))
        if not alive:
            break
        # Scores only fall as a prefix grows (without a length bonus), so stop
        # once no open prefix can beat the finished ones.
        if finished and length_bonus <= 0:
            best_open = max(joint[r, c] for r, c in alive)
            if best_open < max(finished).score:
                break

        rows = np.array([r for r, _ in alive])
        cols = np.array([c for _, c in alive])
        last = candidates[rows, cols]
        prefixes = [prefixes[r] + [int(t)] for r, t in zip(rows, last)]
        attention_score = attention[rows, cols]
        ctc_state = new_n[rows, cols], new_b[rows, cols]
        index = torch.as_tensor(rows, device=device)
        past = [(k[index], v[index]) for k, v in past]
        tokens = torch.as_tensor(last, device=device).unsqueeze(1)

    return sorted(finished, reverse=True) or [Hypothesis(NEG, greedy(torch.as_tensor(log_probs)))]


@torch.inference_mode()
def score_phrases(model, encoded, phrases, ctc_weight=0.3):
    """Joint log-probability of each token list in `phrases` for one utterance."""
    n, device = len(phrases), encoded.device
    longest = max(map(len, phrases))
    out = torch.full((n, longest + 1), -1, device=device)
    for i, tokens in enumerate(phrases):
        out[i, : len(tokens) + 1] = torch.tensor([*tokens, model.eos], device=device)
    keep = out >= 0
    tokens_in = torch.cat([out.new_full((n, 1), model.eos), out[:, :-1].clamp_min(0)], 1)
    memory = [(k.expand(n, -1, -1, -1), v.expand(n, -1, -1, -1)) for k, v in model.decoder.memory(encoded)]
    log_probs = model.decoder(tokens_in, memory)[0].float().log_softmax(-1)
    attention = (log_probs.gather(-1, out.clamp_min(0)[..., None])[..., 0] * keep).sum(1).cpu()

    ctc_log_probs = model.ctc(encoded)[0].cpu()
    lengths = torch.tensor([len(p) for p in phrases])
    ctc = -torch.nn.functional.ctc_loss(
        ctc_log_probs[:, None].expand(-1, n, -1), torch.tensor([t for p in phrases for t in p]),
        torch.full((n,), len(ctc_log_probs)), lengths, blank=BLANK, reduction="none")
    return ((1 - ctc_weight) * attention + ctc_weight * ctc.clamp_min(-1e6)).numpy()
