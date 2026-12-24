"""The camera loop and the command line."""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable
from pathlib import Path

from . import config as configs
from . import samples
from .actions import ActionError, Desktop, DryRun, StopRequested
from .controller import Controller
from .fingerspell import MODEL_PATH, LetterModel, Speller
from .landmarks import CONNECTIONS, Hand

WINDOW = "Gesture (q to quit)"
ESCAPE, BACKSPACE = 27, (8, 127)


def _draw(frame, hand: Hand | None, lines: list[str]):
    """Mirror the frame, as people expect of a camera preview, and draw on it."""
    import cv2

    frame = cv2.flip(frame, 1)
    height, width = frame.shape[:2]
    if hand:
        dots = [(int(width - x * height), int(y * height)) for x, y, _ in hand.points]
        for a, b in CONNECTIONS:
            cv2.line(frame, dots[a], dots[b], (0, 200, 0), 2)
        for dot in dots:
            cv2.circle(frame, dot, 4, (0, 0, 255), -1)
    for i, line in enumerate(lines):
        place = (12, 34 + 34 * i)
        cv2.putText(frame, line, place, cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5)
        cv2.putText(frame, line, place, cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    return frame


def camera_loop(
    source: int | str,
    on_frame: Callable[[Hand | None, float], list[str]],
    on_key: Callable[[int], None] = lambda key: None,
    preview: bool = True,
) -> None:
    """Run until the video ends or the user quits.

    This must be called from the main thread: macOS allows windows nowhere else.
    """
    import cv2

    from .tracker import Tracker

    capture = cv2.VideoCapture(source)
    try:
        if not capture.isOpened():
            hint = " (on macOS, allow it in System Settings > Privacy & Security > Camera)"
            raise RuntimeError(f"cannot open camera or video {source!r}{hint if isinstance(source, int) else ''}")
        # A file is read faster than real time, so take its own clock.
        fps = (capture.get(cv2.CAP_PROP_FPS) or 30.0) if isinstance(source, str) else None
        start, count = time.monotonic(), 0
        with Tracker() as tracker:
            while True:
                ok, frame = capture.read()
                if not ok:
                    if fps is None:
                        raise RuntimeError("the camera stopped sending pictures")
                    return
                now = count / fps if fps else time.monotonic() - start
                count += 1
                hand = tracker.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), now)
                lines = on_frame(hand, now)
                if preview:
                    cv2.imshow(WINDOW, _draw(frame, hand, lines))
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), ESCAPE):
                        return
                    on_key(key)
    finally:
        capture.release()
        if preview:
            cv2.destroyAllWindows()


def _source(args, config: configs.Config) -> int | str:
    if args.source is None:
        return config.camera
    return int(args.source) if args.source.isdigit() else args.source


def run(args, config: configs.Config) -> None:
    controller = Controller(config, DryRun() if args.dry_run else Desktop(config))
    if args.voice:
        from . import voice

        voice.start()
    camera_loop(_source(args, config), lambda hand, now: [controller.update(hand, now)], preview=not args.no_preview)


def spell(args, config: configs.Config) -> None:
    speller = Speller(
        LetterModel.load(args.model),
        config.spell_hold,
        config.grace,
        config.spell_min_confidence,
        config.spell_space_after,
    )

    def on_frame(hand: Hand | None, now: float) -> list[str]:
        before = speller.text
        status = speller.update(hand, now)
        if speller.text != before:
            print(speller.text, flush=True)
        return [status, speller.text[-30:]]

    def on_key(key: int) -> None:
        if key in BACKSPACE:
            speller.backspace()

    camera_loop(_source(args, config), on_frame, on_key, not args.no_preview)


def record(args, config: configs.Config) -> None:
    """Save landmarks of your own hand, as test fixtures or training data."""
    latest: list[Hand | None] = [None]
    count = 0

    def on_frame(hand: Hand | None, now: float) -> list[str]:
        latest[0] = hand
        return [f"{args.label}: {count} saved", "space to save, q to quit"]

    def on_key(key: int) -> None:
        nonlocal count
        if key == ord(" ") and latest[0]:
            samples.append(args.output, [samples.Sample(args.label, args.signer, latest[0])])
            count += 1

    camera_loop(_source(args, config), on_frame, on_key)
    print(f"Saved {count} samples to {args.output}")


def check(args, config: configs.Config) -> None:
    for gesture, binding in config.bindings.items():
        DryRun().perform(gesture, binding)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gesture", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name: str, function, text: str, camera: bool = True) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=text, description=text)
        sub.set_defaults(function=function)
        sub.add_argument("--config", type=Path, help=f"default: {configs.USER_PATH}, if it exists")
        if camera:
            sub.add_argument("--source", help="camera number or video file")
        return sub

    sub = command("run", run, "Control the computer with gestures.")
    sub.add_argument("--dry-run", action="store_true", help="print actions and do nothing")
    sub.add_argument("--voice", action="store_true", help="also take voice commands (uses Google's service)")
    sub.add_argument("--no-preview", action="store_true")
    sub = command("spell", spell, "Turn ASL fingerspelling into text.")
    sub.add_argument("--model", type=Path, default=MODEL_PATH)
    sub.add_argument("--no-preview", action="store_true")
    sub = command("record", record, "Record hand landmarks from the camera.")
    sub.add_argument("label", help="the letter or gesture you are showing")
    sub.add_argument("output", type=Path, help="JSONL file to add to")
    sub.add_argument("--signer", default="me", help="who is signing; keep it the same per person")
    command("check", check, "Check the config and list its mappings.", camera=False)

    args = parser.parse_args(argv)
    try:
        args.function(args, configs.load(args.config))
    except StopRequested:
        print("Stopped: the mouse was moved into a corner of the screen.")
    except KeyboardInterrupt:
        pass
    except (configs.ConfigError, ActionError, RuntimeError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0
