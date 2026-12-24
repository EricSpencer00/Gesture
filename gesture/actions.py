"""Carries out the actions named in the config."""

from __future__ import annotations

import subprocess
import sys

from .config import Binding, Config
from .landmarks import INDEX_TIP, Hand


class ActionError(RuntimeError):
    """An action cannot work on this computer, or failed."""


class StopRequested(Exception):
    """The user pushed the mouse into a screen corner (pyautogui's fail-safe)."""


class DryRun:
    """Prints what would happen."""

    def perform(self, gesture: str, binding: Binding) -> None:
        details = "".join(f" {name}={value!r}" for name, value in binding.options.items())
        print(f"{gesture} -> {binding.action}{details}", flush=True)

    def move_cursor(self, x: float, y: float) -> None:
        pass


class Desktop:
    """Controls the real keyboard, mouse and applications."""

    def __init__(self, config: Config) -> None:
        try:
            import pyautogui
        except Exception as error:  # it raises assorted errors when there is no display
            raise ActionError(f"cannot control this desktop: {error!r}") from error
        pyautogui.PAUSE = 0  # the default sleeps 0.1 s per call, which stalls the camera
        self._gui = pyautogui
        self._width, self._height = pyautogui.size()
        for gesture, binding in config.bindings.items():
            self._check(gesture, binding)

    def _check(self, gesture: str, binding: Binding) -> None:
        """Find mistakes at startup, not the first time the gesture is used."""
        for key in binding.options.get("keys", ()):
            if not self._gui.isValidKey(key):
                raise ActionError(f"gestures.{gesture}: this computer has no key {key!r}")
        if binding.action in ("open_app", "say") and sys.platform != "darwin":
            print(f"warning: gestures.{gesture}: {binding.action} only works on macOS", file=sys.stderr)

    def perform(self, gesture: str, binding: Binding) -> None:
        options = binding.options
        try:
            match binding.action:
                case "keys":
                    self._gui.hotkey(*options["keys"])
                case "click":
                    self._gui.click(button=options.get("button", "left"))
                case "scroll":
                    self._gui.scroll(options["amount"])
                case "open_app":
                    self._spawn(["open", "-a", options["app"]])
                case "say":
                    self._spawn(["say", "--", options["text"]])
                case "run":
                    self._spawn(options["argv"])
        except self._gui.FailSafeException as error:
            raise StopRequested from error

    def move_cursor(self, x: float, y: float) -> None:
        # Stay off the corners: reaching one there is the user's emergency stop.
        px = min(max(round(x * self._width), 1), self._width - 2)
        py = min(max(round(y * self._height), 1), self._height - 2)
        try:
            self._gui.moveTo(px, py)
        except self._gui.FailSafeException as error:
            raise StopRequested from error

    @staticmethod
    def _spawn(argv: list[str]) -> None:
        try:
            subprocess.Popen(argv, stdin=subprocess.DEVNULL)
        except OSError as error:
            raise ActionError(f"cannot run {argv[0]}: {error.strerror}") from error


class Cursor:
    """Maps the index fingertip to a smoothed screen position from 0 to 1."""

    def __init__(self, smoothing: float, margin: float) -> None:
        self._smoothing, self._margin = smoothing, margin
        self._position: tuple[float, float] | None = None

    def reset(self) -> None:
        self._position = None

    def update(self, hand: Hand) -> tuple[float, float]:
        x, y = hand.points[INDEX_TIP][:2]
        # The camera faces the user, so mirror x: moving right moves the cursor right.
        target = (self._spread(1 - x / hand.aspect), self._spread(y))
        if self._position is None:
            self._position = target
        else:
            a = self._smoothing
            self._position = tuple(old + a * (new - old) for old, new in zip(self._position, target, strict=True))
        return self._position

    def _spread(self, value: float) -> float:
        return min(max((value - self._margin) / (1 - 2 * self._margin), 0.0), 1.0)
