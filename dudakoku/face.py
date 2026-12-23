"""From camera frames to the 96x96 mouth crops the model was trained on.

A face is described by four points: right eye, left eye, nose tip and mouth
centre. Each frame is rotated and scaled so that the points match a mean face,
then a square around the mouth is cut out. The mean face and the geometry are
those of Auto-AVSR.
"""
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

CROP = 96           # stored crop
INPUT = 88          # centre part that the model sees
FPS = 25            # frame rate of the training data
MEAN, STD = 0.421, 0.165

# Right eye, left eye, nose, mouth of the Auto-AVSR mean face (256x256 canvas)
MEAN_FACE = np.array([[102.07, 94.27], [156.36, 93.58], [129.00, 135.90], [129.31, 157.82]])

# MediaPipe Face Landmarker indices
RIGHT_EYE, LEFT_EYE, NOSE = (33, 133), (263, 362), (1,)
MOUTH = (61, 291, 0, 17)
INNER_LIPS, MOUTH_CORNERS = (13, 14), (61, 291)

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")


@dataclass
class Face:
    points: np.ndarray   # [4, 2] in pixels
    opening: float       # inner-lip distance relative to mouth width
    box: tuple           # x, y, w, h of the face in pixels
    eye_distance: float


class FaceTracker:
    """Finds the largest face in each frame."""

    def __init__(self, model_path):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        if not Path(model_path).exists():
            raise FileNotFoundError(f"{model_path} is missing; run scripts/download_models.py")
        self.mp = mp
        self.landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            # a buffer instead of a path: paths with non-ASCII letters fail on Windows
            base_options=BaseOptions(model_asset_buffer=Path(model_path).read_bytes()),
            running_mode=vision.RunningMode.VIDEO, num_faces=2))
        self.last_ms = -1

    def __call__(self, rgb, time_ms):
        self.last_ms = max(self.last_ms + 1, int(time_ms))  # must increase
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = self.landmarker.detect_for_video(image, self.last_ms)
        h, w = rgb.shape[:2]
        faces = [self.describe(np.array([(p.x * w, p.y * h) for p in face]))
                 for face in result.face_landmarks]
        return max(faces, key=lambda f: f.box[2] * f.box[3], default=None)

    @staticmethod
    def describe(xy):
        points = np.stack([xy[list(i)].mean(0) for i in (RIGHT_EYE, LEFT_EYE, NOSE, MOUTH)])
        width = np.linalg.norm(xy[MOUTH_CORNERS[0]] - xy[MOUTH_CORNERS[1]])
        opening = np.linalg.norm(xy[INNER_LIPS[0]] - xy[INNER_LIPS[1]]) / max(width, 1e-6)
        low, high = xy.min(0), xy.max(0)
        return Face(points, float(opening), (*low, *(high - low)),
                    float(np.linalg.norm(points[0] - points[1])))

    def close(self):
        self.landmarker.close()


def similarity(src, dst):
    """Least-squares rotation, scale and shift from src to dst (2x3 matrix)."""
    a, b = src - src.mean(0), dst - dst.mean(0)
    norm = max((a ** 2).sum(), 1e-9)
    cos = (a * b).sum() / norm
    sin = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() / norm
    r = np.array([[cos, -sin], [sin, cos]])
    return np.hstack([r, (dst.mean(0) - r @ src.mean(0))[:, None]])


def cut_mouth(gray, points):
    """96x96 grey crop centred on the mouth, upright and at the mean-face scale."""
    m = similarity(points, MEAN_FACE)
    mouth = m[:, :2] @ points[3] + m[:, 2]
    m[:, 2] += CROP / 2 - mouth
    # Averaging over the source pixels avoids aliasing when the face is large
    scale = np.hypot(m[0, 0], m[1, 0])
    if scale < 0.6:
        half = 0.5
        while scale / half < 0.6:
            half /= 2
        gray = cv2.resize(gray, None, fx=half, fy=half, interpolation=cv2.INTER_AREA)
        # pixel centres: x_small = (x + 0.5) * half - 0.5
        shift = 0.5 / half - 0.5
        m = np.hstack([m[:, :2] / half, (m[:, :2] @ np.array([shift, shift]) + m[:, 2])[:, None]])
    return cv2.warpAffine(gray, m, (CROP, CROP), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


class MouthCropper:
    """Smooths the face shape over the last frames and cuts the mouth.

    Only past frames are used, so the same code serves the camera and files.
    The position always comes from the current frame; only shape, rotation and
    scale are averaged. This removes jitter without lagging behind the head.
    """

    def __init__(self, window=7):
        self.history = deque(maxlen=window)

    def __call__(self, gray, points):
        if self.history and np.linalg.norm(points.mean(0) - self.history[-1].mean(0)) > \
                2 * np.linalg.norm(points[0] - points[1]):
            self.history.clear()  # another face or a cut
        self.history.append(points)
        smooth = np.mean(self.history, axis=0)
        return cut_mouth(gray, smooth + points.mean(0) - smooth.mean(0))

    def reset(self):
        self.history.clear()


class Resampler:
    """Turns frames at any rate into a steady 25 fps by picking the nearest one."""

    def __init__(self, fps=FPS):
        self.step, self.next, self.previous = 1.0 / fps, None, None

    def __call__(self, time, item):
        """Returns the items to emit now (none, one, or repeats after a gap)."""
        if self.next is None:
            self.next = time
        out = []
        while self.next <= time + 1e-6:
            nearer_previous = (self.previous is not None
                               and self.next - self.previous[0] < time - self.next)
            out.append(self.previous[1] if nearer_previous else item)
            self.next += self.step
        self.previous = (time, item)
        return out


def to_input(crops):
    """uint8 crops [T, 96, 96] -> float array [T, 88, 88] as the model expects."""
    m = (CROP - INPUT) // 2
    x = np.asarray(crops, dtype=np.float32)[:, m:m + INPUT, m:m + INPUT] / 255.0
    return (x - MEAN) / STD


def read_video(path):
    """Yields (seconds, rgb frame) of a file."""
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for frame in container.decode(stream):
            yield float(frame.pts * stream.time_base), frame.to_ndarray(format="rgb24")


def crops_from_video(path, tracker, start=0.0, end=float("inf")):
    """Mouth crops of a file at 25 fps, and the share of frames with a face."""
    cropper, resample = MouthCropper(), Resampler()
    crops, found, total, leading = [], 0, 0, 0
    for time, rgb in read_video(path):
        if time < start:
            continue
        if time > end:
            break
        for frame in resample(time, rgb):
            total += 1
            face = tracker(frame, total * 1000 / FPS)
            if face is not None:
                found += 1
                crops.append(cropper(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), face.points))
            elif crops:
                crops.append(crops[-1])
            else:
                leading += 1
    # keep crop i at time start + i / FPS even when the video opens without a face
    crops = crops[:1] * leading + crops
    return np.array(crops, dtype=np.uint8).reshape(-1, CROP, CROP), found / max(total, 1)
