import json
from pathlib import Path

import numpy as np
import pytest

from gesture import samples
from gesture.features import FEATURE_COUNT, extract
from gesture.fingerspell import LetterModel, Speller
from gesture.landmarks import Hand

ROOT = Path(__file__).parents[1]
HANDS = {s.label: s.hand for s in samples.load(ROOT / "tests" / "fixtures" / "letters.jsonl")}
FPS = 30


@pytest.fixture(scope="module")
def model():
    return LetterModel.load()


@pytest.fixture
def speller(model):
    return Speller(model)


def show(speller, script, seconds=1.0, start=0.0):
    """Show each letter in turn; a space lowers the hand for the same time."""
    now = start
    for letter in script:
        for _ in range(round(seconds * FPS)):
            speller.update(HANDS.get(letter), now)
            now += 1 / FPS
    return now


def test_covers_the_static_letters(model):
    assert model.labels == list("ABCDEFGHIKLMNOPQRSUVWXY")


@pytest.mark.parametrize("letter", sorted(HANDS))
def test_recorded_letter(model, letter):
    assert model.predict(HANDS[letter])[0] == letter


@pytest.mark.parametrize("letter", sorted(HANDS))
def test_left_hand_reads_the_same(model, letter):
    hand = HANDS[letter]
    left = Hand(hand.points * (-1, 1, 1) + (hand.aspect, 0, 0), "Left", hand.aspect)
    np.testing.assert_allclose(extract(left), extract(hand), atol=1e-9)
    assert model.predict(left)[0] == letter


def test_probabilities(model):
    p = model.probabilities(np.random.default_rng(0).normal(size=(5, FEATURE_COUNT)) * 100)
    np.testing.assert_allclose(p.sum(1), 1)
    assert np.isfinite(p).all()


def test_spells_a_word(speller):
    show(speller, "CLAUDE")
    assert speller.text == "CLAUDE"


def test_passing_shapes_add_nothing(speller):
    show(speller, "ABC", seconds=0.3)
    assert speller.text == ""


def test_lowering_the_hand(speller):
    now = show(speller, "HEL")
    now = show(speller, " ", seconds=0.5, start=now)  # short: lets a letter double
    now = show(speller, "LO", start=now)
    now = show(speller, " ", seconds=5, start=now)  # long: one space, however long
    show(speller, "HI", start=now)
    assert speller.text == "HELLO HI"


def test_no_leading_space(speller):
    show(speller, "  A")
    assert speller.text == "A"


def test_backspace(speller):
    show(speller, "AB")
    speller.backspace()
    assert speller.text == "A"
    speller.backspace()
    speller.backspace()
    assert speller.text == ""


def test_unsure_letters_are_not_added(model):
    speller = Speller(model, min_confidence=1.01)
    show(speller, "A")
    assert speller.text == ""


def test_model_with_other_features_is_refused():
    with pytest.raises(ValueError, match="train it again"):
        LetterModel(["A"], 0, 1, np.zeros((1, 3)), np.zeros(1))


def test_report_matches_the_metrics():
    metrics = json.loads((ROOT / "docs" / "fingerspelling-metrics.json").read_text())
    accuracy = f"{metrics['unseen_signer_accuracy']:.1%}"
    for name in ("docs/fingerspelling-accuracy.md", "README.md"):
        assert accuracy in (ROOT / name).read_text(encoding="utf-8")
