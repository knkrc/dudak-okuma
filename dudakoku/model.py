"""Lip-reading model: 3D conv + ResNet-18, 12 Conformer blocks, 6 decoder blocks.

The architecture is the one of Auto-AVSR (Ma et al., ICASSP 2023,
https://github.com/mpc001/auto_avsr, Apache 2.0). This is a compact
re-implementation whose parameter names match the public checkpoints, so they
load without conversion. tests/test_model.py compares the two numerically.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

BLANK = 0
IGNORE = -1


# ---------------------------------------------------------------- front-end


class BasicBlock(nn.Module):
    def __init__(self, inplanes, planes, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = None
        if stride != 1 or inplanes != planes:
            self.downsample = nn.Sequential(
                nn.Conv2d(inplanes, planes, 1, stride, bias=False), nn.BatchNorm2d(planes)
            )

    def forward(self, x):
        out = F.silu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.silu(out + (x if self.downsample is None else self.downsample(x)))


class ResNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Sequential(BasicBlock(64, 64, 1), BasicBlock(64, 64, 1))
        self.layer2 = nn.Sequential(BasicBlock(64, 128, 2), BasicBlock(128, 128, 1))
        self.layer3 = nn.Sequential(BasicBlock(128, 256, 2), BasicBlock(256, 256, 1))
        self.layer4 = nn.Sequential(BasicBlock(256, 512, 2), BasicBlock(512, 512, 1))

    def forward(self, x):
        return self.layer4(self.layer3(self.layer2(self.layer1(x)))).mean((2, 3))


class Frontend(nn.Module):
    """Mouth crops [B, T, 88, 88] to features [B, T, 512].

    Each output frame depends on two frames before and two after it
    (CONTEXT), which is what lets the live mode compute features only once.
    """

    CONTEXT = 2

    def __init__(self):
        super().__init__()
        self.frontend3D = nn.Sequential(
            nn.Conv3d(1, 64, (5, 7, 7), (1, 2, 2), (2, 3, 3), bias=False),
            nn.BatchNorm3d(64),
            nn.SiLU(),
            nn.MaxPool3d((1, 3, 3), (1, 2, 2), (0, 1, 1)),
        )
        self.trunk = ResNet()

    def forward(self, x):
        batch, time = x.shape[:2]
        x = self.frontend3D(x.unsqueeze(1))
        x = x.transpose(1, 2).flatten(0, 1)
        return self.trunk(x).view(batch, time, -1)


# ---------------------------------------------------------------- attention


def sinusoids(positions, dim):
    """Sine/cosine embedding of a 1-D tensor of positions."""
    div = torch.exp(torch.arange(0, dim, 2, device=positions.device, dtype=torch.float32)
                    * -(math.log(10000.0) / dim))
    angles = positions.float().unsqueeze(1) * div
    out = torch.zeros(len(positions), dim, device=positions.device)
    out[:, 0::2] = angles.sin()
    out[:, 1::2] = angles.cos()
    return out


class Attention(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.heads, self.head_dim, self.p = heads, dim // heads, dropout
        self.linear_q = nn.Linear(dim, dim)
        self.linear_k = nn.Linear(dim, dim)
        self.linear_v = nn.Linear(dim, dim)
        self.linear_out = nn.Linear(dim, dim)

    def split(self, x):
        return x.view(x.shape[0], -1, self.heads, self.head_dim).transpose(1, 2)

    def merge(self, x):
        return self.linear_out(x.transpose(1, 2).flatten(2))

    def keys(self, memory):
        return self.split(self.linear_k(memory)), self.split(self.linear_v(memory))

    def forward(self, x, kv, mask=None, causal=False):
        """mask: bool, True where attention is allowed."""
        q = self.split(self.linear_q(x))
        out = F.scaled_dot_product_attention(
            q, *kv, attn_mask=mask, is_causal=causal, dropout_p=self.p if self.training else 0.0)
        return self.merge(out)


class RelativeAttention(Attention):
    """Self-attention with relative positions (Transformer-XL)."""

    def __init__(self, dim, heads, dropout=0.0):
        super().__init__(dim, heads, dropout)
        self.linear_pos = nn.Linear(dim, dim, bias=False)
        self.pos_bias_u = nn.Parameter(torch.empty(heads, dim // heads))
        self.pos_bias_v = nn.Parameter(torch.empty(heads, dim // heads))
        nn.init.xavier_uniform_(self.pos_bias_u)
        nn.init.xavier_uniform_(self.pos_bias_v)

    @staticmethod
    def shift(x):
        """[B, h, T, 2T-1] scores by relative distance to [B, h, T, T] by position."""
        b, h, t, n = x.shape
        x = F.pad(x, (1, 0)).view(b, h, n + 1, t)
        return x[:, :, 1:].reshape(b, h, t, n)[..., :t]

    def forward(self, x, pos, mask=None):
        q, (k, v) = self.split(self.linear_q(x)), self.keys(x)
        p = self.split(self.linear_pos(pos))
        u, w = self.pos_bias_u.unsqueeze(1), self.pos_bias_v.unsqueeze(1)
        bias = self.shift((q + w) @ p.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if mask is not None:
            bias = bias.masked_fill(~mask, float("-inf"))
        q = q + u
        out = F.scaled_dot_product_attention(
            q, k.to(q.dtype), v.to(q.dtype), attn_mask=bias.to(q.dtype),
            dropout_p=self.p if self.training else 0.0)
        return self.merge(out)


class FeedForward(nn.Module):
    def __init__(self, dim, hidden, dropout):
        super().__init__()
        self.w_1 = nn.Linear(dim, hidden)
        self.w_2 = nn.Linear(hidden, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w_2(self.dropout(F.relu(self.w_1(x))))


def layer_norm(dim):
    return nn.LayerNorm(dim, eps=1e-12)


# ------------------------------------------------------------------ encoder


class ConvModule(nn.Module):
    def __init__(self, dim, kernel):
        super().__init__()
        self.pointwise_cov1 = nn.Conv1d(dim, 2 * dim, 1)
        self.depthwise_conv = nn.Conv1d(dim, dim, kernel, padding=kernel // 2, groups=dim)
        self.norm = nn.BatchNorm1d(dim)
        self.pointwise_cov2 = nn.Conv1d(dim, dim, 1)

    def forward(self, x, pad=None):
        x = F.glu(self.pointwise_cov1(x.transpose(1, 2)), dim=1)
        if pad is not None:
            # Without this, padding leaks into real frames and a clip is encoded
            # differently depending on what else is in its batch.
            x = x.masked_fill(pad.unsqueeze(1), 0.0)
        x = F.silu(self.norm(self.depthwise_conv(x)))
        return self.pointwise_cov2(x).transpose(1, 2)


class EncoderLayer(nn.Module):
    def __init__(self, dim, heads, hidden, kernel, dropout):
        super().__init__()
        self.feed_forward_macaron = FeedForward(dim, hidden, dropout)
        self.self_attn = RelativeAttention(dim, heads)
        self.conv_module = ConvModule(dim, kernel)
        self.feed_forward = FeedForward(dim, hidden, dropout)
        self.norm_ff_macaron = layer_norm(dim)
        self.norm_mha = layer_norm(dim)
        self.norm_conv = layer_norm(dim)
        self.norm_ff = layer_norm(dim)
        self.norm_final = layer_norm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, pos, mask, pad):
        x = x + 0.5 * self.dropout(self.feed_forward_macaron(self.norm_ff_macaron(x)))
        x = x + self.dropout(self.self_attn(self.norm_mha(x), pos, mask))
        x = x + self.dropout(self.conv_module(self.norm_conv(x), pad))
        x = x + 0.5 * self.dropout(self.feed_forward(self.norm_ff(x)))
        return self.norm_final(x)


class Encoder(nn.Module):
    def __init__(self, dim, heads, hidden, layers, kernel, dropout):
        super().__init__()
        self.scale = math.sqrt(dim)
        self.encoders = nn.ModuleList(
            EncoderLayer(dim, heads, hidden, kernel, dropout) for _ in range(layers))
        self.after_norm = layer_norm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, pad=None):
        time, dim = x.shape[1:]
        pos = sinusoids(torch.arange(time - 1, -time, -1, device=x.device), dim).unsqueeze(0)
        x, pos = self.dropout(x * self.scale), self.dropout(pos.to(x.dtype))
        mask = None if pad is None else ~pad[:, None, None, :]
        for layer in self.encoders:
            x = layer(x, pos, mask, pad)
        return self.after_norm(x)


# ------------------------------------------------------------------ decoder


class DecoderLayer(nn.Module):
    def __init__(self, dim, heads, hidden, dropout):
        super().__init__()
        self.self_attn = Attention(dim, heads, dropout)
        self.src_attn = Attention(dim, heads, dropout)
        self.feed_forward = FeedForward(dim, hidden, dropout)
        self.norm1, self.norm2, self.norm3 = layer_norm(dim), layer_norm(dim), layer_norm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, memory_kv, memory_mask, past=None):
        """past: (k, v) of earlier tokens when decoding one token at a time."""
        y = self.norm1(x)
        k, v = self.self_attn.keys(y)
        if past is not None:
            k, v = torch.cat([past[0], k], 2), torch.cat([past[1], v], 2)
        x = x + self.dropout(self.self_attn(y, (k, v), causal=x.shape[1] > 1))
        x = x + self.dropout(self.src_attn(self.norm2(x), memory_kv, memory_mask))
        x = x + self.dropout(self.feed_forward(self.norm3(x)))
        return x, (k, v)


class Decoder(nn.Module):
    def __init__(self, vocab, dim, heads, hidden, layers, dropout):
        super().__init__()
        self.scale = math.sqrt(dim)
        self.embed = nn.Sequential(nn.Embedding(vocab, dim))
        self.decoders = nn.ModuleList(
            DecoderLayer(dim, heads, hidden, dropout) for _ in range(layers))
        self.after_norm = layer_norm(dim)
        self.output_layer = nn.Linear(dim, vocab)
        self.dropout = nn.Dropout(dropout)

    def memory(self, encoded):
        """Keys and values of the encoder output, computed once per utterance."""
        return [layer.src_attn.keys(encoded) for layer in self.decoders]

    def forward(self, tokens, memory, memory_mask=None, past=None):
        start = 0 if past is None else past[0][0].shape[2]
        positions = torch.arange(start, start + tokens.shape[1], device=tokens.device)
        x = self.embed(tokens) * self.scale
        x = self.dropout(x + sinusoids(positions, x.shape[-1]).to(x.dtype))
        new = []
        for i, layer in enumerate(self.decoders):
            x, kv = layer(x, memory[i], memory_mask, None if past is None else past[i])
            new.append(kv)
        return self.output_layer(self.after_norm(x)), new


# -------------------------------------------------------------------- model


class CTC(nn.Module):
    def __init__(self, vocab, dim, dropout):
        super().__init__()
        self.ctc_lo = nn.Linear(dim, vocab)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.ctc_lo(self.dropout(x)).float().log_softmax(-1)


class LipReader(nn.Module):
    def __init__(self, vocab, dim=768, heads=12, hidden=3072, encoder_layers=12,
                 decoder_layers=6, kernel=31, dropout=0.1, ctc_weight=0.3, smoothing=0.1):
        super().__init__()
        self.config = dict(vocab=vocab, dim=dim, heads=heads, hidden=hidden,
                           encoder_layers=encoder_layers, decoder_layers=decoder_layers,
                           kernel=kernel, dropout=dropout, ctc_weight=ctc_weight,
                           smoothing=smoothing)
        self.vocab, self.eos = vocab, vocab - 1  # one symbol starts and ends a sentence
        self.ctc_weight, self.smoothing = ctc_weight, smoothing
        self.frontend = Frontend()
        self.proj_encoder = nn.Linear(512, dim)
        self.encoder = Encoder(dim, heads, hidden, encoder_layers, kernel, dropout)
        self.decoder = Decoder(vocab, dim, heads, hidden, decoder_layers, dropout)
        self.ctc = CTC(vocab, dim, dropout)

    def encode(self, video, pad=None):
        return self.encode_features(self.frontend(video), pad)

    def encode_features(self, features, pad=None):
        return self.encoder(self.proj_encoder(features), pad)

    def forward(self, video, lengths, targets):
        """video [B, T, 88, 88]; lengths [B]; targets [B, L] padded with IGNORE."""
        time = video.shape[1]
        pad = torch.arange(time, device=video.device)[None] >= lengths[:, None]
        encoded = self.encode(video, pad)

        real = targets != IGNORE
        n_tokens = real.sum(1)
        log_probs = self.ctc(encoded).transpose(0, 1)
        ctc = F.ctc_loss(log_probs, targets[real], lengths, n_tokens, blank=BLANK,
                         reduction="none", zero_infinity=True)

        batch = len(targets)
        eos = targets.new_full((batch, 1), self.eos)
        tokens_in = torch.cat([eos, targets.masked_fill(~real, self.eos)], 1)
        tokens_out = torch.cat([targets, targets.new_full((batch, 1), IGNORE)], 1)
        tokens_out[torch.arange(batch, device=targets.device), n_tokens] = self.eos
        logits, _ = self.decoder(tokens_in, self.decoder.memory(encoded), ~pad[:, None, None, :])
        logits = logits.float()
        attention = F.cross_entropy(logits.transpose(1, 2), tokens_out, ignore_index=IGNORE,
                                    label_smoothing=self.smoothing, reduction="sum") / batch
        with torch.no_grad():
            keep = tokens_out != IGNORE
            accuracy = (logits.argmax(-1) == tokens_out)[keep].float().mean()
        ctc = ctc.mean()
        return {
            "loss": self.ctc_weight * ctc + (1 - self.ctc_weight) * attention,
            "ctc": ctc.detach(), "attention": attention.detach(), "accuracy": accuracy,
        }


VOCAB_LAYERS = ("decoder.embed.0.", "decoder.output_layer.", "ctc.ctc_lo.")


def load_pretrained(model, path, same_vocab):
    """Load a public Auto-AVSR checkpoint.

    same_vocab=False keeps the new, random vocabulary layers of `model` and
    returns their parameter names (they need a higher learning rate).
    """
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not same_vocab:
        state = {k: v for k, v in state.items() if not k.startswith(VOCAB_LAYERS)}
    result = model.load_state_dict(state, strict=False)
    allowed = [] if same_vocab else [k for k in result.missing_keys if k.startswith(VOCAB_LAYERS)]
    if result.unexpected_keys or set(result.missing_keys) != set(allowed):
        raise ValueError(f"checkpoint does not fit: {result}")
    return allowed
