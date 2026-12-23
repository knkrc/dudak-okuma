"""Pause and continue a training run from another program. Standard library only."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class Lock:
    """Held by a run while it trains. The system releases it even after a crash."""

    def __init__(self, folder):
        self.path, self.file = Path(folder) / "lock", None

    def acquire(self, wait=0.0):
        deadline = time.time() + wait
        self.path.parent.mkdir(parents=True, exist_ok=True)
        file = open(self.path, "a+b")
        while True:
            try:
                file.seek(0)
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.file = file
                return True
            except OSError:
                if time.time() >= deadline:
                    file.close()
                    return False
                time.sleep(0.05)

    def release(self):
        if self.file:
            self.file.close()
            self.file = None


class Run:
    def __init__(self, name="tr", root=ROOT):
        self.name, self.root = name, Path(root)
        self.folder = self.root / "runs" / name
        self.process = None

    def running(self):
        if self.process is not None and self.process.poll() is None:
            return True  # started here, may not have reached its lock yet
        if not self.folder.exists():
            return False
        lock = Lock(self.folder)
        free = lock.acquire()
        lock.release()
        return not free

    def pause(self):
        """The run saves its state and ends, which frees the GPU."""
        (self.folder / "STOP").touch()

    def resume(self, hours=5.0, command=None):
        self.folder.mkdir(parents=True, exist_ok=True)
        if not self.running():
            (self.folder / "STOP").unlink(missing_ok=True)  # left over from the last pause
        python = Path(sys.executable)
        if python.name.lower() == "pythonw.exe":
            python = python.with_name("python.exe")
        command = command or [str(python), "-u", str(self.root / "scripts/train.py")]
        with open(self.folder / "output.txt", "wb") as output:
            self.process = subprocess.Popen(
                [*command, "--run", self.name, "--hours", str(hours)], cwd=self.root,
                stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def failure(self):
        """Last line of a run started here that ended with an error."""
        if self.process is None or self.process.poll() in (None, 0):
            return None
        lines = (self.folder / "output.txt").read_text(encoding="utf-8", errors="replace").strip().splitlines()
        return lines[-1] if lines else f"exit code {self.process.returncode}"

    def progress(self):
        """Newest records of the log: how far the run is and when it last spoke."""
        found = {}
        path = self.folder / "log.jsonl"
        if path.exists():
            with open(path, "rb") as f:
                f.seek(max(0, path.stat().st_size - 400_000))
                lines = f.read().decode("utf-8", errors="replace").splitlines()
            for line in reversed(lines):
                try:
                    record = json.loads(line)
                except ValueError:
                    continue  # cut off, or being written right now
                found.setdefault("newest", record)
                found.setdefault(record.get("kind"), record)
                if record.get("kind") == "start":
                    break
        return found
