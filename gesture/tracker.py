"""Finds hands in images with MediaPipe's Hand Landmarker."""

from __future__ import annotations

import hashlib
import os
import ssl
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

from .landmarks import Hand

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)  # fmt: skip
MODEL_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
CACHE = Path.home() / ".cache" / "gesture" / "hand_landmarker.task"


def _matches(data: bytes) -> bool:
    return hashlib.sha256(data).hexdigest() == MODEL_SHA256


def fetch_model(path: Path = CACHE) -> Path:
    """Return the hand model, downloading it (8 MB) the first time."""
    if path.exists() and _matches(path.read_bytes()):
        return path
    context = ssl.create_default_context()
    try:  # Python from python.org has no certificates of its own on macOS
        import certifi

        context.load_verify_locations(certifi.where())
    except ImportError:
        pass
    print("Downloading the hand tracking model (8 MB)...", flush=True)
    with urllib.request.urlopen(MODEL_URL, timeout=60, context=context) as response:
        data = response.read()
    if not _matches(data):
        raise RuntimeError("the downloaded hand model has the wrong checksum")
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, partial = tempfile.mkstemp(dir=path.parent)
    with os.fdopen(handle, "wb") as file:
        file.write(data)
    os.replace(partial, path)
    return path


class Tracker:
    """Give it RGB images that are not mirrored, or left and right hands swap."""

    def __init__(self, model: Path | None = None, video: bool = True) -> None:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp, self._video = mp, video
        mode = vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model or fetch_model())),
            running_mode=mode,
            num_hands=1,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ms = -1

    def detect(self, rgb: np.ndarray, now: float = 0.0) -> Hand | None:
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        if self._video:
            self._last_ms = max(self._last_ms + 1, int(now * 1000))  # must always increase
            result = self._landmarker.detect_for_video(image, self._last_ms)
        else:
            result = self._landmarker.detect(image)
        if not result.hand_landmarks:
            return None
        points = [(p.x, p.y, p.z) for p in result.hand_landmarks[0]]
        height, width = rgb.shape[:2]
        return Hand.from_normalized(points, result.handedness[0][0].category_name, width, height)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> Tracker:
        return self

    def __exit__(self, *_) -> None:
        self.close()
