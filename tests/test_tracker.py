"""Real MediaPipe on real photos. Downloads files, so it runs only with GESTURE_E2E=1."""

import os

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("GESTURE_E2E") != "1", reason="set GESTURE_E2E=1 to run")

PHOTOS = {"thumb_up": "thumbs_up", "victory": "victory", "pointing_up": "point", "fist": "fist"}


@pytest.fixture(scope="module")
def photos():
    from scripts.build_fixtures import fetch_photo

    return {name: fetch_photo(name) for name in PHOTOS}


def test_photo_to_gesture(photos):
    from gesture.gestures import classify
    from gesture.tracker import Tracker

    with Tracker(video=False) as tracker:
        for name, gesture in PHOTOS.items():
            hand = tracker.detect(photos[name])
            assert (hand.handedness, classify(hand)) == ("Right", gesture)


def test_video_to_actions(photos, tmp_path, capsys):
    import cv2
    import numpy as np

    from gesture.app import main
    from gesture.config import DEFAULT_PATH

    path = str(tmp_path / "hands.avi")
    video = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 30, (360, 360))
    blank = np.full((360, 360, 3), 200, np.uint8)
    for picture in (photos["thumb_up"], blank, photos["fist"], blank, photos["victory"], blank):
        frame = cv2.resize(cv2.cvtColor(picture, cv2.COLOR_RGB2BGR), (360, 360))
        for _ in range(25):
            video.write(frame)
    video.release()

    argv = ["run", "--dry-run", "--no-preview", "--source", path, "--config", str(DEFAULT_PATH)]
    assert main(argv) == 0
    fired = [line.split(" -> ")[0] for line in capsys.readouterr().out.splitlines() if " -> " in line]
    assert list(dict.fromkeys(fired)) == ["thumbs_up", "victory"]
