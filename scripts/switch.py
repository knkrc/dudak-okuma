"""A switch for the training: off saves and frees the GPU, on continues.

    python scripts/switch.py                 # window
    python scripts/switch.py --lang tr       # in Turkish
"""
import argparse
import sys
import tkinter as tk
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dudakoku.control import Run  # noqa: E402

PAPER, INK, SOFT, LINE, LIP, PALE = "#EAE6EE", "#241529", "#6C5C75", "#CFC5D6", "#C2365F", "#E7BCCB"
TEXTS = {
    "tr": {
        "title": "Eğitim anahtarı", "on": "Eğitim sürüyor", "off": "Eğitim duraklatıldı", "new": "Eğitim başlamadı",
        "starting": "Başlatılıyor", "saving": "Kaydediliyor", "done": "Eğitim tamamlandı", "failed": "Başlatılamadı",
        "on_hint": "Duraklatmak için anahtara bas.\nBu pencereyi kapatsan da eğitim sürer.",
        "off_hint": "Ekran kartı boş, ilerleme kayıtlı.\nSürdürmek için anahtara bas.",
        "new_hint": "Başlatmak için anahtara bas.", "starting_hint": "Bir iki dakika sürebilir.",
        "saving_hint": "Bitene kadar bilgisayarı kapatma.", "done_hint": "Bütün turlar bitti.",
        "busy": "Ekran kartı dolu. Oyunu veya render'ı kapatıp yeniden dene.",
        "progress": lambda p, h: f"%{p:.1f} bitti".replace(".", ",") + (f", yaklaşık {h:.0f} saat eğitim kaldı" if h else ""),
    },
    "en": {
        "title": "Training switch", "on": "Training", "off": "Training is paused", "new": "Training has not started",
        "starting": "Starting", "saving": "Saving", "done": "Training is complete", "failed": "Could not start",
        "on_hint": "Press the switch to pause.\nTraining goes on if you close this window.",
        "off_hint": "The GPU is free and progress is saved.\nPress the switch to continue.",
        "new_hint": "Press the switch to start.", "starting_hint": "This can take a minute or two.",
        "saving_hint": "Keep the computer on until this is done.", "done_hint": "All epochs are finished.",
        "busy": "The GPU is in use. Close the game or render and try again.",
        "progress": lambda p, h: f"{p:.1f}% done" + (f", about {h:.0f} hours of training left" if h else ""),
    },
}


def state(run, pausing):
    """What the window should show: (state, percent or None, hours left or None, error or None)."""
    seen = run.progress()
    total = seen.get("start", {}).get("total_updates")
    step = seen.get("newest", {}).get("step", seen.get("train", seen.get("start", {})).get("step"))
    percent = 100 * step / total if total and step is not None else None
    hours = seen.get("train", {}).get("hours_left")
    if run.running():
        if pausing or (run.folder / "STOP").exists():
            return "saving", percent, None, None
        # the log of an earlier session ends with "stop" until the new one has loaded
        ready = seen.get("newest", {}).get("kind") not in (None, "stop")
        return ("on" if ready else "starting"), percent, hours, None
    if error := run.failure():
        return "failed", percent, None, error
    if percent is None:
        return "new", None, None, None
    return ("done" if step >= total else "off"), percent, hours, None


class Window:
    def __init__(self, run, hours, language):
        self.run, self.hours, self.text = run, hours, TEXTS[language]
        self.pausing, self.shown = False, None
        self.root = root = tk.Tk()
        root.title(self.text["title"])
        root.configure(bg=PAPER, padx=32, pady=28)
        root.resizable(False, False)
        self.canvas = tk.Canvas(root, width=184, height=96, bg=PAPER, highlightthickness=3,
                                highlightbackground=PAPER, highlightcolor=INK, takefocus=1, cursor="hand2")
        self.canvas.pack()
        self.word = tk.Label(root, bg=PAPER, fg=INK, font=("Segoe UI Semibold", 19))
        self.word.pack(pady=(16, 0))
        self.amount = tk.Label(root, bg=PAPER, fg=INK, font=("Segoe UI", 11))
        self.amount.pack(pady=(2, 0))
        self.hint = tk.Label(root, bg=PAPER, fg=SOFT, font=("Segoe UI", 10), width=44, height=3, wraplength=330)
        self.hint.pack(pady=(8, 0))
        self.canvas.bind("<Button-1>", self.press)
        for key in ("<space>", "<Return>"):
            self.canvas.bind(key, self.press)
        self.canvas.focus_set()
        self.refresh()

    def draw(self, name):
        on, moving = name in ("on", "starting"), name in ("starting", "saving")
        track, c = PALE if moving else LIP if on else LINE, self.canvas
        c.delete("all")
        for x in (6, 98):
            c.create_oval(x, 6, x + 86, 92, fill=track, outline=track)
        c.create_rectangle(49, 6, 141, 92, fill=track, outline=track)
        x = 106 if on else 14
        c.create_oval(x, 14, x + 70, 84, fill="#F6F3F8", outline="#F6F3F8")
        c.configure(cursor="watch" if moving else "hand2")

    def press(self, _=None):
        name = state(self.run, self.pausing)[0]
        if name in ("on", "starting"):
            self.pausing = True
            self.run.pause()
        elif name in ("off", "new", "failed"):
            self.pausing = False
            self.run.resume(self.hours)
        self.update()

    def update(self):
        name, percent, hours, error = state(self.run, self.pausing)
        if self.pausing and name == "saving":
            self.run.pause()  # a run that was just starting removes an older request
        elif name != "saving":
            self.pausing = False
        hint = self.text.get(name + "_hint", "")
        if error:
            hint = self.text["busy"] if "GPU memory" in error else error[-180:]
        amount = "" if percent is None else self.text["progress"](percent, hours)
        if self.shown != (name, amount, hint):
            self.shown = (name, amount, hint)
            self.draw(name)
            self.word.configure(text=self.text[name])
            self.amount.configure(text=amount)
            self.hint.configure(text=hint)

    def refresh(self):
        self.update()
        self.root.after(1000, self.refresh)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="tr")
    p.add_argument("--hours", type=float, default=5, help="longest session after switching on")
    p.add_argument("--lang", choices=TEXTS, default="en")
    args = p.parse_args()
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    Window(Run(args.run), args.hours, args.lang).root.mainloop()


if __name__ == "__main__":
    main()
