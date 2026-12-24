"""Connects hands to actions. Has no camera or window code, so it can be tested."""

from __future__ import annotations

import sys

from .actions import ActionError, Cursor
from .config import CONTINUOUS, Config
from .engine import HoldDetector
from .gestures import classify
from .landmarks import Hand


class Controller:
    def __init__(self, config: Config, backend) -> None:
        self._config, self._backend = config, backend
        self._detector = HoldDetector(config.hold, config.grace)
        self._cursor = Cursor(config.cursor_smoothing, config.cursor_margin)

    def update(self, hand: Hand | None, now: float) -> str:
        """Process one frame and return a status line for the preview."""
        gesture = classify(hand) if hand else None
        binding = self._config.bindings.get(gesture) if gesture else None

        if hand and binding and binding.action in CONTINUOUS:
            self._backend.move_cursor(*self._cursor.update(hand))
        else:
            self._cursor.reset()

        fired = self._detector.update(gesture, now, binding.repeat if binding else None)
        if fired and binding and binding.action not in CONTINUOUS | {"none"}:
            try:
                self._backend.perform(fired, binding)
            except ActionError as error:
                print(f"error: {fired}: {error}", file=sys.stderr)
        if gesture is None:
            return "no gesture" if hand else "no hand"
        return f"{gesture}: {binding.action if binding else 'not mapped'}"
