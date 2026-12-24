from pathlib import Path

import numpy as np
import pytest

from gesture import samples
from gesture.gestures import GESTURES, classify
from gesture.landmarks import Hand

RECORDED = list(samples.load(Path(__file__).parent / "fixtures" / "gestures.jsonl"))


def rotated(hand: Hand, degrees: float) -> Hand:
    a = np.radians(degrees)
    turn = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    return Hand(hand.points @ turn.T, hand.handedness, hand.aspect)


def mirrored(hand: Hand) -> Hand:
    other = {"Left": "Right", "Right": "Left"}[hand.handedness]
    return Hand(hand.points * (-1, 1, 1) + (hand.aspect, 0, 0), other, hand.aspect)


@pytest.mark.parametrize("sample", RECORDED, ids=lambda s: f"{s.label}-{s.signer}")
class TestRecordedHands:
    def test_is_recognized(self, sample):
        assert (classify(sample.hand) or "none") == sample.label

    def test_other_hand_is_recognized(self, sample):
        assert (classify(mirrored(sample.hand)) or "none") == sample.label

    def test_size_and_position_do_not_matter(self, sample):
        hand = Hand(sample.hand.points * 0.3 + (0.5, 0.1, 0), sample.hand.handedness)
        assert (classify(hand) or "none") == sample.label


def test_thumbs_down_is_an_inverted_thumbs_up():
    up = next(s.hand for s in RECORDED if s.label == "thumbs_up")
    assert classify(rotated(up, 180)) == "thumbs_down"
    assert classify(rotated(up, 90)) is None


def test_every_gesture_has_a_recording():
    assert {s.label for s in RECORDED} | {"thumbs_down"} == {*GESTURES, "none"}


@pytest.mark.parametrize("points", [np.zeros((20, 3)), np.full((21, 3), np.nan)])
def test_bad_landmarks_are_refused(points):
    with pytest.raises(ValueError):
        Hand(points)


def test_samples_survive_a_round_trip(tmp_path):
    samples.append(tmp_path / "a.jsonl", RECORDED[:2])
    samples.append(tmp_path / "a.jsonl", RECORDED[2:3])
    again = list(samples.load(tmp_path / "a.jsonl"))
    assert [s.label for s in again] == [s.label for s in RECORDED[:3]]
    np.testing.assert_allclose(again[0].hand.points, RECORDED[0].hand.points, atol=1e-5)


def test_bad_sample_names_its_line(tmp_path):
    (tmp_path / "a.jsonl").write_text('{"label": "A"}\n')
    with pytest.raises(ValueError, match="a.jsonl:1"):
        list(samples.load(tmp_path / "a.jsonl"))
