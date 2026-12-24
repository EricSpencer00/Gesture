"""Turn the public seven-signer image dataset into landmark samples.

    git clone https://github.com/mon95/Sign-Language-and-Static-gesture-recognition-using-sklearn
    python -m scripts.extract_landmarks <clone>/Dataset.zip data/letters.jsonl

The dataset has no licence, so neither its images nor the full landmark file is
kept in this repository.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import zipfile
from pathlib import Path

import cv2
import numpy as np

from gesture import samples
from gesture.tracker import Tracker

SHA256 = "691c7fc7f3d95a7e42b289f00337dc7766bb611e9b1297180410b744c5e590ce"
NAME = re.compile(r"Dataset/(user_\d+)/([A-Z])\d\.jpg")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("zip", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    if hashlib.sha256(args.zip.read_bytes()).hexdigest() != SHA256:
        raise SystemExit("this is not the version of Dataset.zip that the report describes")
    found, missed = [], []
    with zipfile.ZipFile(args.zip) as archive, Tracker(video=False) as tracker:
        for name in sorted(archive.namelist()):
            if not (match := NAME.fullmatch(name)):
                continue
            image = cv2.imdecode(np.frombuffer(archive.read(name), np.uint8), cv2.IMREAD_COLOR)
            hand = tracker.detect(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            if hand:
                found.append(samples.Sample(match[2], match[1], hand))
            else:
                missed.append(name)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(samples.dump(s) + "\n" for s in found), encoding="utf-8")
    print(f"{len(found)} hands found, {len(missed)} images without one {missed}")


if __name__ == "__main__":
    main()
