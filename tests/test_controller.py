from pathlib import Path

import numpy as np
import pytest

from gesture import samples
from gesture.actions import ActionError, Cursor
from gesture.config import load, parse
from gesture.controller import Controller
from gesture.landmarks import INDEX_TIP, Hand

HANDS = {s.label: s.hand for s in samples.load(Path(__file__).parent / "fixtures" / "gestures.jsonl")}
FPS = 30


class Recorder:
    def __init__(self, error=None):
        self.performed, self.moves, self.error = [], [], error

    def perform(self, gesture, binding):
        self.performed.append((gesture, binding.action))
        if self.error:
            raise self.error

    def move_cursor(self, x, y):
        self.moves.append((x, y))


def play(controller, *script, start=0):
    """Feed (hand name or None, frame count) steps at 30 frames per second."""
    frame = start
    for name, count in script:
        for _ in range(count):
            controller.update(HANDS.get(name), frame / FPS)
            frame += 1


@pytest.fixture
def backend():
    return Recorder()


@pytest.fixture
def controller(backend):
    return Controller(load(Path(__file__).parents[1] / "gesture" / "default_config.toml"), backend)


def test_held_gesture_fires_once(controller, backend):
    play(controller, ("open_palm", 90))
    assert backend.performed == [("open_palm", "keys")]


def test_passing_gesture_does_not_fire(controller, backend):
    play(controller, ("open_palm", 6), ("fist", 30), (None, 30))
    assert backend.performed == []


def test_gesture_can_be_made_again(controller, backend):
    play(controller, ("pinch", 20), (None, 10), ("pinch", 20))
    assert backend.performed == [("pinch", "click")] * 2


def test_tracking_dropout_does_not_fire_twice(controller, backend):
    play(controller, ("open_palm", 20), (None, 2), ("open_palm", 20))
    assert backend.performed == [("open_palm", "keys")]


def test_repeat(controller, backend):
    play(controller, ("thumbs_up", 60))  # 2 s: one at 0.4 s, then every 0.3 s
    assert 5 <= len(backend.performed) <= 6


def test_pointing_moves_the_cursor_and_does_nothing_else(controller, backend):
    play(controller, ("point", 30))
    assert len(backend.moves) == 30
    assert backend.performed == []


def test_failed_action_does_not_stop_the_loop(capsys):
    backend = Recorder(ActionError("no such app"))
    controller = Controller(parse({"gestures": {"fist": {"action": "open_app", "app": "X"}}}), backend)
    play(controller, ("fist", 20), (None, 10), ("fist", 20))
    assert len(backend.performed) == 2
    assert "no such app" in capsys.readouterr().err


def test_unmapped_gesture_is_ignored(backend):
    controller = Controller(parse({}), backend)
    assert controller.update(HANDS["fist"], 0.0) == "fist: not mapped"


def fingertip_at(x, y, aspect=1.5):
    points = np.zeros((21, 3))
    points[INDEX_TIP] = (x * aspect, y, 0)
    return Hand(points, aspect=aspect)


def test_cursor_is_mirrored_and_reaches_the_edges():
    def at(x, y):
        return Cursor(smoothing=1.0, margin=0.1).update(fingertip_at(x, y))

    assert at(0.5, 0.5) == pytest.approx((0.5, 0.5))
    assert at(0.1, 0.1) == pytest.approx((1.0, 0.0))
    assert at(1.2, 0.95) == (0.0, 1.0)


def test_cursor_smoothing():
    cursor = Cursor(smoothing=0.5, margin=0.0)
    cursor.update(fingertip_at(0.5, 0.0))
    assert cursor.update(fingertip_at(0.5, 1.0))[1] == pytest.approx(0.5)
    cursor.reset()
    assert cursor.update(fingertip_at(0.5, 1.0))[1] == 1.0
