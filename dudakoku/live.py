"""Live reading: camera frames in, text out.

Two threads. `vision` finds the mouth in every frame and decides when somebody
is speaking. `reading` runs the model: again and again on the unfinished
sentence for the live text, and once with a beam search when it ends.
"""
import json
import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from . import decode
from .face import FPS, FaceTracker, MouthCropper, Resampler
from .reader import MAX_SECONDS, ROOT, LiveSentence, Reader, available_languages
from .text import NORMALIZE, error_rates

MIN_NEW = 4         # new frames before the live text is computed again (0.16 s)
SHORTEST = 12       # frames; anything shorter is not speech
LONG = 7.0           # seconds after which a short pause is enough to end a sentence
SHORT_PAUSE = 0.28
OTHER_PENALTY = 6.0  # how much better free text must fit before a command is rejected


class SpeechDetector:
    """Decides from lip movement alone when a sentence starts and ends."""

    def __init__(self, threshold=0.022, pause=0.7):
        self.threshold, self.pause = threshold, pause
        self.openings, self.active, self.quiet = [], False, 0

    def __call__(self, opening):
        """Returns 'start', 'end' or None. opening is None when no face is visible."""
        self.openings = (self.openings + [opening])[-12:]
        seen = [o for o in self.openings if o is not None]
        moving = opening is not None and len(seen) >= 6 and float(np.std(seen)) > self.threshold
        if moving:
            self.quiet = 0
            if not self.active:
                self.active = True
                return "start"
        elif self.active:
            self.quiet += 1
            if self.quiet >= self.pause * FPS:
                self.active = False
                return "end"
        return None

    def reset(self):
        self.openings, self.active, self.quiet = [], False, 0


def quietest(openings, first, last):
    """Frame in [first, last) around which the lips move least: the best place to cut."""
    values = np.array([np.nan if o is None else o for o in openings], dtype=float)
    values = np.nan_to_num(values, nan=0.0)
    spread = [values[max(0, i - 3): i + 4].std() + 0.2 * values[i] for i in range(first, last)]
    return first + int(np.argmin(spread))


class Readers:
    """Keeps loaded models, so that switching the language is instant."""

    def __init__(self, device=None):
        self.device, self.loaded, self.lock = device, {}, threading.Lock()

    def get(self, language):
        with self.lock:
            if language not in self.loaded:
                reader = Reader(language, self.device)
                reader.read(np.zeros((25, 96, 96), np.uint8), 2)  # the first run is slow
                self.loaded[language] = reader
            return self.loaded[language]


class Session:
    """One open page. `send` receives dictionaries and may be called from any thread."""

    def __init__(self, readers, send, face_model=ROOT / "models/face_landmarker.task"):
        self.readers, self.send = readers, send
        self.frames = queue.Queue(maxsize=50)
        self.tracker, self.detector = FaceTracker(face_model), SpeechDetector()
        self.cropper, self.resampler = MouthCropper(), Resampler()
        self.settings = {"language": available_languages()[0], "live": True, "final": True, "manual": False,
                         "task": "free", "commands": [], "prompt": "", "keep": False, "beam": 10}
        self.before = []             # crops just before speech was noticed
        self.sentence = None         # crops, arrival times of the sentence in progress
        self.wake = threading.Condition()
        self.finished = queue.Queue()
        self.closed = False
        self.threads = [threading.Thread(target=self.guard, args=(f,), daemon=True)
                        for f in (self.vision, self.reading)]
        for thread in self.threads:
            thread.start()

    # -------------------------------------------------------------- control

    def configure(self, changes):
        known = {k: v for k, v in changes.items() if k in self.settings}
        if "pause" in changes:
            self.detector.pause = float(np.clip(changes["pause"], 0.3, 2.0))
        if known.get("language", self.settings["language"]) not in available_languages():
            known.pop("language")
            self.send({"type": "error", "text": "no_model"})
        self.settings.update(known)
        if "language" in known or "manual" in known:
            self.cancel()

    def push(self, seconds, jpeg):
        try:
            self.frames.put_nowait((seconds, time.perf_counter(), jpeg))
        except queue.Full:
            self.send({"type": "slow"})

    def talk(self, on):
        """Start or end a sentence by hand."""
        with self.wake:
            if on and self.sentence is None:
                self.begin()
            elif not on and self.sentence is not None:
                self.end()

    def cancel(self):
        with self.wake:
            self.sentence, self.before = None, []
            self.detector.reset()
        self.send({"type": "idle"})

    def close(self):
        self.closed = True
        with self.wake:
            self.wake.notify_all()

    def guard(self, work):
        try:
            work()
        except Exception as error:  # a dead thread would look like a frozen page
            self.send({"type": "error", "text": f"{type(error).__name__}: {error}"})
            raise

    # --------------------------------------------------------------- vision

    def begin(self, crops=None, openings=None):
        crops = list(self.before) if crops is None else crops
        self.sentence = {"crops": crops, "openings": openings or [None] * len(crops), "arrived": time.perf_counter(),
                         "spoke": time.perf_counter(), "quiet": 0, "draft": "", "drafts": 0,
                         "settings": dict(self.settings)}
        self.send({"type": "start"})

    def split(self):
        """The sentence is as long as the model can read: cut it at a quiet moment and go on."""
        s, n = self.sentence, len(self.sentence["crops"])
        at = quietest(s["openings"], n // 2, n - 5)
        rest, openings = s["crops"][at:], s["openings"][at:]
        s["crops"], s["quiet"] = s["crops"][:at], 0
        self.end()
        self.begin(rest, openings)

    def end(self):
        done, self.sentence = self.sentence, None
        self.before = []
        # keep a few frames of the closing pause, drop the rest
        extra = max(0, done["quiet"] - 5)
        done["crops"] = done["crops"][: len(done["crops"]) - extra]
        if len(done["crops"]) >= SHORTEST:
            self.finished.put(done)
        else:
            self.send({"type": "idle"})
        self.wake.notify_all()

    def vision(self):
        ticks, crop = 0, None
        while not self.closed:
            try:
                seconds, arrived, jpeg = self.frames.get(timeout=0.2)
            except queue.Empty:
                continue
            for data in self.resampler(seconds, jpeg):
                image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    continue
                ticks += 1
                face = self.tracker(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), ticks * 1000 / FPS)
                if face is not None:
                    crop = self.cropper(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), face.points)
                self.mouth(crop, face, arrived)
                self.send({"type": "lips", "opening": None if face is None else round(face.opening, 3),
                           "speaking": self.sentence is not None,
                           "far": face is not None and face.eye_distance < 35})
                if ticks % 3 == 0 and crop is not None and face is not None:
                    self.send({"type": "crop", "jpeg": cv2.imencode(".jpg", crop)[1].tobytes()})
        self.tracker.close()

    def mouth(self, crop, face, arrived):
        with self.wake:
            event = self.detector(None if face is None else face.opening)
            if not self.settings["manual"]:
                if event == "start" and self.sentence is None:
                    self.begin()
                elif event == "end" and self.sentence is not None:
                    self.end()
            if crop is None:
                return
            if self.sentence is None:
                self.before = (self.before + [crop])[-(6 if self.settings["manual"] else 16):]
                return
            s = self.sentence
            s["crops"].append(crop)
            s["openings"].append(None if face is None else face.opening)
            s["arrived"], s["quiet"] = arrived, self.detector.quiet
            if self.detector.quiet == 0:
                s["spoke"] = arrived
            if len(s["crops"]) >= MAX_SECONDS * FPS:
                self.split()
            elif (not s["settings"]["manual"] and len(s["crops"]) > LONG * FPS
                  and self.detector.quiet >= SHORT_PAUSE * FPS):
                self.end()
                self.detector.reset()
            self.wake.notify_all()

    # -------------------------------------------------------------- reading

    def reading(self):
        live, owner, used = None, None, 0
        while not self.closed:
            with self.wake:
                self.wake.wait_for(lambda: self.closed or not self.finished.empty() or (
                    self.sentence is not None and self.sentence["settings"]["live"]
                    and self.sentence["settings"]["task"] != "commands"
                    and len(self.sentence["crops"]) - (used if owner is self.sentence else 0) >= MIN_NEW), 0.5)
                current = self.sentence
                new = [] if current is None else current["crops"][used if owner is current else 0:]
                arrived = 0 if current is None else current["arrived"]
            if self.closed:
                return
            if not self.finished.empty():
                self.finish(self.finished.get())
                continue
            if current is None or len(new) < MIN_NEW or not current["settings"]["live"] \
                    or current["settings"]["task"] == "commands":
                continue
            reader = self.readers.get(current["settings"]["language"])
            if owner is not current:
                live, owner, used = LiveSentence(reader), current, 0
            live.add(new)
            used += len(new)
            if used < SHORTEST:
                continue
            current["draft"] = reader.draft(live.encode())
            current["drafts"] += 1
            self.send({"type": "draft", "text": current["draft"],
                       "delay": round(time.perf_counter() - arrived, 3)})

    def finish(self, done):
        settings = done["settings"]
        reader = self.readers.get(settings["language"])
        crops = np.stack(done["crops"])
        encoded = reader.encode(reader.features(crops))
        result = {"type": "final", "live": settings["live"], "seconds": round(len(crops) / FPS, 2)}
        # The last live update: same method, over exactly the frames of the final text
        done["draft"] = reader.draft(encoded) if settings["live"] else ""
        normalize = NORMALIZE[settings["language"]]
        if settings["task"] == "commands" and settings["commands"]:
            result.update(self.command(reader, encoded, settings["commands"], normalize))
        else:
            result["draft"] = done["draft"]
            result["text"] = reader.final(encoded, settings["beam"]) if settings["final"] else done["draft"]
        result["delay"] = round(time.perf_counter() - done["spoke"], 3)
        if settings["task"] == "measure" and settings["prompt"]:
            prompt = normalize(settings["prompt"])
            result["prompt"] = settings["prompt"]
            result["errors"] = {name: error_rates([prompt], [text]) for name, text in
                                (("draft", done["draft"]), ("final", result["text"]))}
            if settings["keep"]:
                self.keep(crops, settings, result)
        self.send(result)

    @staticmethod
    def command(reader, encoded, commands, normalize):
        phrases = [(c, reader.tokenizer.encode(normalize(c))) for c in commands]
        phrases = [(c, t) for c, t in phrases if 0 < len(t) <= encoded.shape[1]]
        if not phrases:
            return {"text": "", "command": None}
        free = decode.beam(reader.model, encoded, 5, reader.ctc_weight)[0]
        scores = decode.score_phrases(reader.model, encoded, [t for _, t in phrases], reader.ctc_weight)
        all_scores = np.append(scores, free.score - OTHER_PENALTY)
        chance = np.exp(all_scores - np.logaddexp.reduce(all_scores))
        best = int(scores.argmax())
        return {"command": phrases[best][0] if chance[best] >= 0.5 else None, "text": phrases[best][0],
                "chance": round(float(chance[best]), 3), "heard": reader.text(free.tokens)}

    @staticmethod
    def keep(crops, settings, result):
        """Mouth crops and the sentence that was read, for personal fine-tuning. Never leaves this computer."""
        folder = ROOT / "recordings" / settings["language"]
        folder.mkdir(parents=True, exist_ok=True)
        name = folder / time.strftime("%Y%m%d-%H%M%S")
        np.savez_compressed(name.with_suffix(".npz"), crops=crops)
        Path(name.with_suffix(".json")).write_text(json.dumps(
            {k: result[k] for k in ("prompt", "draft", "text", "errors", "seconds", "delay")},
            ensure_ascii=False, indent=1), encoding="utf-8")
