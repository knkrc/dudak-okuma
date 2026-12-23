"""Loads a trained model for one language and reads mouth crops."""
import time
from pathlib import Path

import numpy as np
import torch

from . import decode
from .face import to_input
from .model import Frontend, LipReader
from .text import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "en": {"weights": "pretrained/vsr_trlrs2lrs3vox2avsp_base.pth", "tokenizer": "assets/en",
           "ctc_weight": 0.1},
    "tr": {"weights": "models/tr/model.pth", "tokenizer": "assets/tr", "ctc_weight": 0.3},
}
MAX_SECONDS = 16  # longest sentence; the models were trained on clips up to this length


def best_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def available_languages():
    return [name for name, m in MODELS.items() if (ROOT / m["weights"]).exists()]


class Reader:
    def __init__(self, language, device=None, weights=None):
        info = MODELS[language]
        folder = ROOT / info["tokenizer"]
        self.language, self.device = language, torch.device(device or best_device())
        self.tokenizer = Tokenizer(folder / "tokenizer.model", folder / "units.txt")
        self.ctc_weight = info["ctc_weight"]
        state = torch.load(weights or ROOT / info["weights"], map_location="cpu",
                           weights_only=True, mmap=True)
        self.model = LipReader(len(self.tokenizer))
        self.model.load_state_dict(state.get("model", state))
        # Half precision doubles the speed on a GPU; the CPU is faster without it
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.model.to(self.device, self.dtype).eval().requires_grad_(False)

    def tensor(self, crops):
        return torch.from_numpy(to_input(crops)).to(self.device, self.dtype).unsqueeze(0)

    @torch.inference_mode()
    def features(self, crops):
        return self.model.frontend(self.tensor(crops))

    @torch.inference_mode()
    def encode(self, features):
        return self.model.encode_features(features)

    def text(self, tokens):
        return self.tokenizer.decode(tokens)

    @torch.inference_mode()
    def draft(self, encoded):
        return self.text(decode.greedy(self.model.ctc(encoded)[0]))

    def final(self, encoded, beam_size=10):
        best = decode.beam(self.model, encoded, beam_size, self.ctc_weight)
        return self.text(best[0].tokens)

    def read(self, crops, beam_size=10):
        """Whole sentence at once: {'final', 'draft', 'seconds'}."""
        start = time.perf_counter()
        encoded = self.encode(self.features(crops))
        return {"draft": self.draft(encoded), "final": self.final(encoded, beam_size),
                "seconds": time.perf_counter() - start}


class LiveSentence:
    """Reads a sentence while it is being spoken.

    The front-end runs once per frame. The encoder then reads everything seen
    so far again, so earlier words are corrected as more context arrives.
    """

    def __init__(self, reader):
        self.reader, self.crops, self.done = reader, [], None

    def add(self, crops):
        self.crops.extend(crops)

    @torch.inference_mode()
    def encode(self):
        c = Frontend.CONTEXT
        ready = 0 if self.done is None else self.done.shape[1]
        first = max(0, ready - c)
        new = self.reader.features(np.stack(self.crops[first:]))[:, ready - first:]
        features = new if self.done is None else torch.cat([self.done, new], 1)
        # The last two frames have not seen their right neighbours yet
        self.done = features[:, : max(0, features.shape[1] - c)]
        return self.reader.encode(features)
