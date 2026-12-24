"""Reads the static letters of the ASL alphabet from hand landmarks."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .engine import HoldDetector
from .features import FEATURE_COUNT, extract
from .landmarks import Hand

MODEL_PATH = Path(__file__).parent / "models" / "fingerspelling.npz"


class LetterModel:
    """Multinomial logistic regression over landmark features."""

    def __init__(self, labels, mean, scale, weights, bias) -> None:
        self.labels = [str(label) for label in labels]
        self._mean, self._scale, self._weights, self._bias = mean, scale, weights, bias
        if weights.shape != (len(self.labels), FEATURE_COUNT):
            raise ValueError("model does not match this version's features; train it again")

    @classmethod
    def load(cls, path: str | Path = MODEL_PATH) -> LetterModel:
        with np.load(path, allow_pickle=False) as data:
            return cls(*(data[name] for name in ("labels", "mean", "scale", "weights", "bias")))

    def save(self, path: str | Path) -> None:
        np.savez_compressed(
            path, labels=np.array(self.labels), mean=self._mean, scale=self._scale,
            weights=self._weights, bias=self._bias,
        )  # fmt: skip

    def probabilities(self, features: np.ndarray) -> np.ndarray:
        logits = (np.asarray(features) - self._mean) / self._scale @ self._weights.T + self._bias
        exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
        return exp / exp.sum(axis=-1, keepdims=True)

    def predict(self, hand: Hand) -> tuple[str, float]:
        """The most likely letter and its probability."""
        p = self.probabilities(extract(hand))
        best = int(p.argmax())
        return self.labels[best], float(p[best])


class Speller:
    """Builds text from held letters. Lowering the hand ends the word.

    To double a letter, relax or lower the hand briefly between the two.
    """

    def __init__(self, model: LetterModel, hold=0.7, grace=0.15, min_confidence=0.6, space_after=1.2) -> None:
        self._model, self._min, self._space_after = model, min_confidence, space_after
        self._detector = HoldDetector(hold, grace)
        self._hand_seen: float | None = None
        self.text = ""

    def update(self, hand: Hand | None, now: float) -> str:
        """Process one frame and return a status line for the preview."""
        if hand is None:
            self._detector.update(None, now)
            gone = self._hand_seen is not None and now - self._hand_seen >= self._space_after
            if gone and self.text and not self.text.endswith(" "):
                self.text += " "
            return "no hand"
        self._hand_seen = now
        letter, confidence = self._model.predict(hand)
        sure = confidence >= self._min
        self.text += self._detector.update(letter if sure else None, now) or ""
        return f"{letter if sure else '?'}  {confidence:.0%}"

    def backspace(self) -> None:
        self.text = self.text[:-1]
