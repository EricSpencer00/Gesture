"""Record the landmark fixtures in tests/fixtures from real photos.

    python -m scripts.build_fixtures data/letters.jsonl

Gestures come from MediaPipe's public test images and, where those have none, from
the letter dataset. See tests/fixtures/README.md.
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from gesture import samples
from gesture.tracker import Tracker

ASSETS = "https://storage.googleapis.com/mediapipe-assets/"
PHOTOS = {
    "thumb_up": "thumbs_up",
    "victory": "victory",
    "pointing_up": "point",
    "pointing_up_rotated": "point",
    "fist": "fist",
    "left_hands": "open_palm",
    "right_hands": "open_palm",
}
# (letter, signer) -> gesture; "none" is a shape that must not trigger anything.
LETTERS = {
    ("F", "user_3"): "pinch",
    ("F", "user_7"): "pinch",
    ("Y", "user_4"): "call_me",
    ("Y", "user_7"): "call_me",
    ("W", "user_3"): "three",
    ("W", "user_4"): "three",
    ("L", "user_4"): "none",
    ("I", "user_5"): "none",
    ("O", "user_6"): "none",
}
OUT = Path(__file__).parents[1] / "tests" / "fixtures"


def fetch_photo(name: str) -> np.ndarray:
    with urllib.request.urlopen(f"{ASSETS}{name}.jpg", timeout=60) as response:
        image = cv2.imdecode(np.frombuffer(response.read(), np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("letters", type=Path, help="output of scripts.extract_landmarks")
    args = parser.parse_args()

    # Keep the sixth of each signer's ten images: mid-burst, chosen before looking at results.
    grouped: dict[tuple[str, str], list[samples.Sample]] = {}
    for sample in samples.load(args.letters):
        grouped.setdefault((sample.label, sample.signer), []).append(sample)
    middle = {key: group[5] for key, group in grouped.items()}

    gestures = []
    with Tracker(video=False) as tracker:
        for photo, gesture in PHOTOS.items():
            gestures.append(samples.Sample(gesture, f"mediapipe/{photo}", tracker.detect(fetch_photo(photo))))
    for (letter, signer), gesture in LETTERS.items():
        gestures.append(samples.Sample(gesture, f"{signer}/{letter}5", middle[letter, signer].hand))
    letters = [middle[key] for key in sorted(middle) if key[1] == "user_3" and key[0] != "T"]

    for name, rows in (("gestures", gestures), ("letters", letters)):
        (OUT / f"{name}.jsonl").write_text("".join(samples.dump(s) + "\n" for s in rows), encoding="utf-8")
        print(f"{name}: {len(rows)}")


if __name__ == "__main__":
    main()
