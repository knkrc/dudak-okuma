import numpy as np

from dudakoku.face import FPS, MEAN_FACE, MouthCropper, Resampler, cut_mouth, similarity
from dudakoku.live import SpeechDetector, quietest


def run(detector, openings):
    return [(i, e) for i, o in enumerate(openings) if (e := detector(o))]


def test_detector_finds_one_sentence():
    still, talk = [0.03] * 40, list(0.2 + 0.15 * np.sin(np.arange(60)))
    events = run(SpeechDetector(pause=0.6), still + talk + still)
    assert [e for _, e in events] == ["start", "end"]
    assert 40 <= events[0][0] <= 46
    assert 100 + 0.6 * FPS - 1 <= events[1][0] <= 100 + 0.6 * FPS + 13


def test_detector_ends_when_face_disappears():
    talk = list(0.2 + 0.15 * np.sin(np.arange(40)))
    assert [e for _, e in run(SpeechDetector(), talk + [None] * 30)] == ["start", "end"]


def test_long_speech_is_cut_in_the_pause():
    openings = list(0.2 + 0.15 * np.sin(np.arange(200)))
    openings[140:150] = [0.02] * 10
    assert 141 <= quietest(openings, 100, 195) <= 148


def test_resampler_gives_25_fps():
    for fps in (15, 24, 30, 60):
        r = Resampler()
        out = [x for i in range(fps * 4) for x in r(i / fps, i)]
        assert abs(len(out) - 100) <= 3 and out == sorted(out)
        assert max(abs(x / fps - k / 25) for k, x in enumerate(out)) <= 0.5 / fps + 1e-6


def test_crop_is_upright_and_same_scale():
    """The same face, turned and at another size, gives the same crop."""
    rng = np.random.default_rng(0)
    face = np.kron(rng.integers(0, 255, (32, 32)), np.ones((8, 8))).astype(np.uint8)
    import cv2
    face = cv2.GaussianBlur(face, (0, 0), 6)
    straight = cut_mouth(face, MEAN_FACE)
    for angle, scale in ((12, 1.0), (-15, 1.6), (0, 3.0)):
        m = cv2.getRotationMatrix2D((128, 128), angle, scale)
        m[:, 2] += 128 * scale
        size = int(256 * scale + 256)
        turned = cv2.warpAffine(face, m, (size, size))
        points = MEAN_FACE @ m[:, :2].T + m[:, 2]
        assert np.abs(similarity(points, MEAN_FACE)[:, :2] @ m[:, :2] - np.eye(2)).max() < 1e-6
        difference = np.abs(cut_mouth(turned, points).astype(int) - straight)[8:-8, 8:-8]
        assert difference.mean() < 2, (angle, scale, difference.mean())


def test_cropper_follows_the_head_without_delay():
    image = np.zeros((400, 600), np.uint8)
    cropper = MouthCropper()
    for shift in range(0, 100, 10):
        image[:] = 0
        points = MEAN_FACE + [shift, 0]
        x, y = points[3].round().astype(int)
        image[y - 2: y + 3, x - 2: x + 3] = 255
        crop = cropper(image, points)
        yy, xx = np.nonzero(crop > 100)
        assert abs(xx.mean() - 47.5) < 1.5 and abs(yy.mean() - 47.5) < 1.5


def test_speech_longer_than_the_model_can_read_goes_on_in_a_new_sentence():
    import queue
    import threading

    from dudakoku.face import Face
    from dudakoku.live import Session
    from dudakoku.reader import MAX_SECONDS

    s = object.__new__(Session)
    s.settings = {"manual": False, "live": True}
    s.detector, s.wake, s.finished = SpeechDetector(), threading.Condition(), queue.Queue()
    s.before, s.sentence, sent = [], None, []
    s.send = sent.append
    total = int(MAX_SECONDS * FPS * 1.6)
    for i in range(total):
        opening = 0.2 + 0.15 * np.sin(i)
        s.mouth(np.full((96, 96), i % 256, np.uint8), Face(None, opening, None, 60.0), 0.0)
    first = s.finished.get_nowait()
    assert s.sentence is not None and s.finished.empty()  # still listening
    values = [int(c[0, 0]) for c in first["crops"] + s.sentence["crops"]]
    assert values == [i % 256 for i in range(total)][-len(values):]  # no frame lost or doubled
    assert [m["type"] for m in sent] == ["start", "start"]
