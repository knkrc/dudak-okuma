import json
import subprocess
import sys
import time

import pytest

sys.path.insert(0, "scripts")
from dudakoku.control import Lock, Run

FAKE = """
import json, pathlib, sys, time
sys.path.insert(0, {root!r})
from dudakoku.control import Lock
folder = pathlib.Path("runs") / sys.argv[sys.argv.index("--run") + 1]
lock = Lock(folder)
if not lock.acquire(wait=3): sys.exit("already training")
(folder / "STOP").unlink(missing_ok=True)
def log(**v): open(folder / "log.jsonl", "a").write(json.dumps(v) + "\\n")
log(kind="start", step=0, total_updates=200)
log(kind="train", step=50, hours_left=12.0)
while not (folder / "STOP").exists(): time.sleep(0.02)
log(kind="stop", step=60)
"""


def until(check, seconds=15):
    end = time.time() + seconds
    while not check():
        assert time.time() < end, "timed out"
        time.sleep(0.05)


@pytest.fixture
def run(tmp_path):
    from dudakoku.control import ROOT
    (tmp_path / "fake.py").write_text(FAKE.format(root=str(ROOT)))
    r = Run("t", tmp_path)
    r.command = [sys.executable, str(tmp_path / "fake.py")]
    yield r
    if r.process and r.process.poll() is None:
        r.process.kill()


def test_only_one_holder_and_free_after_a_crash(tmp_path):
    code = (f"import sys, time; sys.path.insert(0, '.'); from dudakoku.control import Lock; "
            f"l = Lock({str(tmp_path)!r}); print(l.acquire(), flush=True); time.sleep(60)")
    other = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    assert other.stdout.readline().strip() == "True"
    assert not Lock(tmp_path).acquire()
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(other.pid)], capture_output=True) \
        if sys.platform == "win32" else other.kill()
    other.wait()
    mine = Lock(tmp_path)
    assert mine.acquire(wait=5)
    mine.release()


def test_switch_off_and_on_again(run):
    from switch import state
    assert state(run, False)[0] == "new"
    for _ in range(2):
        run.resume(5, run.command)
        assert state(run, False)[0] in ("starting", "on")  # not "saving" from the last pause
        until(lambda: state(run, False)[0] == "on")
        assert state(run, False)[1:3] == (25.0, 12.0)
        second = Run("t", run.root)  # another window, or Claude, sees the same
        assert second.running() and state(second, False)[0] == "on"
        run.pause()
        assert state(run, False)[0] in ("saving", "off")
        until(lambda: not run.running())
        name, percent, _, error = state(run, False)
        assert (name, percent, error) == ("off", 30.0, None)


def test_second_start_is_refused(run):
    from switch import state
    run.resume(5, run.command)
    until(lambda: state(run, False)[0] == "on")
    second = Run("t", run.root)
    second.resume(5, run.command)
    second.process.wait(15)
    assert "already training" in second.failure()
    assert run.process.poll() is None
    run.pause()
    until(lambda: not run.running())


def test_half_written_log_line_is_skipped(run):
    run.folder.mkdir(parents=True)
    good = json.dumps({"kind": "start", "step": 7, "total_updates": 70})
    (run.folder / "log.jsonl").write_text(good + '\n{"kind": "tra')
    assert run.progress()["newest"]["step"] == 7
